"""Bind delivered zero-control feedback to a later receipt at the same observation."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from hashlib import sha256
import json
import re

from ..contracts import STATIC_KEYS
from ..model_accounting import attempt_archive, run_transport


FEEDBACK_EVENTS = frozenset(('planning_result', 'path_validation', 'planning_feedback'))
REQUIRED_DEPENDENCIES = ('body', 'cameras', 'execution', 'planner')


def _refusal(kind, payload):
    if type(payload.get('executed_actions')) is not int or payload['executed_actions'] != 0:
        return None
    if (kind == 'planning_result' and payload.get('path_returned') is False
            and payload.get('status') not in (None, '', 'Success')):
        return 'no_usable_planner_path'
    if kind == 'path_validation' and payload.get('status') == 'NEEDS_WORK':
        return 'path_validation_rejected'
    if kind == 'planning_feedback' and payload.get('status') == 'cost_limit_rejected':
        return 'cost_limit_rejected'
    return None


def _decision_positions(sources, turns):
    times = [turn['time'] for turn in turns]
    if times != sorted(set(times)):
        return {}
    candidates = defaultdict(list)
    for source in sources.values():
        if source['kind'] != 'policy_decision':
            continue
        payload = source['payload']
        index = bisect_right(times, source['wall_time']) - 1
        if index < 0 or payload.get('phase') == 'terminal_review':
            continue
        turn = turns[index]
        if (payload.get('call_id') in (None, turn['attempt'])
                and payload.get('observation_id') == turn['observation']
                and payload.get('tool') == turn['tool']
                and payload.get('arguments') == turn['arguments']):
            candidates[index].append(source['sequence'])
    return {sequences[0]: index for index, sequences in candidates.items() if len(sequences) == 1}


def _delivered_tool_text(run, receiving, original):
    if (run / 'api_calls.jsonl').is_file():
        archive = run / 'api'
    else:
        _, archive = attempt_archive(run, run_transport(run))
    path = archive / receiving['attempt'] / 'input' / 'prompt.txt'
    try:
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != receiving['input_sha256']:
            return ()
        messages = json.loads(raw)['conversation']
        message, = [m for m in messages if isinstance(m, dict) and m.get('role') == 'tool'
                    and m.get('tool_call_id') == original]
        value = message['content']
        if isinstance(value, str):
            return (value,)
        if isinstance(value, list):
            return tuple(part['text'] for part in value
                         if isinstance(part, dict) and part.get('type') == 'text')
    except (OSError, ValueError, TypeError, KeyError):
        return ()
    return ()


def _observed_feedback(run, sources, turns):
    assignments = _decision_positions(sources, turns)
    moved = set()
    for source in sources.values():
        if source['kind'] != 'receipt':
            continue
        payload = source['payload']
        actions = payload.get('executed_actions')
        if type(actions) is not int or actions != 0 or payload.get('unknown_command') is not None:
            moved.add(payload.get('call_id'))
    position = None
    delivered = {}
    feedback = defaultdict(list)
    for source in sources.values():
        if source['kind'] == 'policy_decision':
            position = assignments.get(source['sequence'])
            continue
        if source['kind'] not in FEEDBACK_EVENTS or position is None or position + 1 >= len(turns):
            continue
        original, receiving = turns[position], turns[position + 1]
        payload = source['payload']
        result = _refusal(source['kind'], payload)
        observation = original['observation']
        if (not result or original['attempt'] in moved or receiving['session'] != original['session']
                or receiving['position'] != original['position'] + 1
                or not source['wall_time'] < receiving['time']
                or payload.get('before_observation_id') != observation
                or receiving['observation'] != observation or observation not in sources):
            continue
        if position not in delivered:
            delivered[position] = _delivered_tool_text(run, receiving, original['attempt'])
        matches = [part for part in delivered[position] if isinstance(part, str)
                   and re.search(r'(?<![\w:])' + re.escape(source['id']) + r'(?![\w:])', part)]
        if len(matches) != 1:
            continue
        feedback[observation].append((source, receiving, {
            'event': source['id'], 'event_sha256': source['sha256'], 'result': result,
            'planning_attempt': original['attempt'], 'planning_input_sha256': original['input_sha256'],
            'receiving_attempt': receiving['attempt'], 'receiving_input_sha256': receiving['input_sha256'],
            'tool_result_sha256': sha256(matches[0].encode()).hexdigest(),
        }))
    return feedback


def _same_static_contract(observation, receipt, feedback):
    origin = observation.get('dependencies', {})
    if not all(origin.get(key) for key in REQUIRED_DEPENDENCIES):
        return False
    return all(
        source.get('dependencies', {}).get(key) == origin.get(key)
        for source in (receipt, feedback) for key in STATIC_KEYS
    )


def _same_physical_start(observation, execution_observation, receipt):
    step = observation.get('env_step')
    if type(step) is not int or step != receipt.get('env_start'):
        return False
    physics = observation.get('capture_timing', {}).get('physics_step_after')
    start = receipt.get('physics_start')
    if execution_observation is observation:
        return (physics is None and start is None) or (type(physics) is int and physics == start)
    return (type(physics) is int and physics == start
            and execution_observation.get('env_step') == step
            and execution_observation.get('capture_timing', {}).get('physics_step_after') == start)


def attach_prior_feedback(run, sources, turns, records):
    """Annotate an existing authored interval without ranking or granting raw reads."""
    found = _observed_feedback(run, sources, turns)
    by_attempt = {turn['attempt']: turn for turn in turns}
    for identity, record in records.items():
        movement = by_attempt[record['action_attempt']]
        observation = sources[movement['observation']]['payload']
        receipt = sources[identity]['payload']
        before = sources[receipt['before_observation']]['payload']
        if not _same_physical_start(observation, before, receipt):
            continue
        earlier = [
            item for source, receiving, item in found.get(movement['observation'], ())
            if source['wall_time'] <= movement['time']
            and receiving['session'] == movement['session']
            and receiving['position'] <= movement['position']
            and _same_static_contract(observation, receipt, source['payload'])
        ]
        if earlier:
            record['prior_planner_feedback'] = {
                'observation': movement['observation'],
                'records': earlier,
                'scope': 'Confirmed delivered planner feedback before this receipt. It records a zero-control '
                         'result at that observation. Physical feasibility and later applicability require separate evidence.',
            }
    return found
