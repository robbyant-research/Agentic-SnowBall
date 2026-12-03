"""Archive the actor's own public words beside the receipt that preceded them."""

import json
from pathlib import Path

from ..information import text_available
from ..public_events import read_policy_event
from ..readout import size
from ..transport.accepted_actor_inputs import accepted_actor_inputs
from .actor_continuations import attach_continuations, verified_motion
from .planner_feedback import FEEDBACK_EVENTS, attach_prior_feedback


PUBLIC_SOURCE_KINDS = frozenset(('observation', 'receipt', 'policy_decision')) | FEEDBACK_EVENTS


def _public_motion_sources(run, through):
    sources = {}
    with (run / 'events.jsonl').open() as stream:
        for line in stream:
            ref = json.loads(line)
            if ref['sequence'] > through:
                break
            if ref['visibility'] != 'policy':
                continue
            if ref['kind'] in PUBLIC_SOURCE_KINDS:
                sources[ref['id']] = read_policy_event(run, ref)
            if ref['sequence'] == through:
                boundary = sources.get(ref['id']) or read_policy_event(run, ref)
                return sources, boundary['wall_time']
    raise ValueError('The event frontier must name a registered policy-visible event')


def _words(arguments):
    fields = ('note', 'boundary_reason', 'conclusion', 'uncertainty', 'reason', 'hindsight')
    words = {key: arguments[key] for key in fields
             if isinstance(arguments.get(key), str) and arguments[key].strip()}
    for key in ('decision_question_use', 'observed_interval_basis'):
        value = arguments.get(key)
        if isinstance(value, dict) and isinstance(value.get('observed'), str) and value['observed'].strip():
            words[f'{key}.observed'] = value['observed']
    return words if text_available(words) else {}


def _executed_receipt(sources, observation, turn, accepted):
    after = observation['payload']
    effect = sources.get(after.get('after_receipt'))
    if effect is None or effect['kind'] != 'receipt':
        return None
    receipt = effect['payload']
    action = accepted.get(receipt.get('call_id'))
    if action is None:
        return None
    if (action['session'] != turn['session'] or action['position'] >= turn['position']
            or not effect['sequence'] < observation['sequence'] or observation['wall_time'] > turn['time']):
        return None
    boundary = verified_motion(sources, effect, action)
    if boundary is None:
        return None
    before, action_observation = boundary
    return before, effect, action_observation


def collect(run, *, through, continuations=False):
    """Read immutable public motion and accepted native replies through one frontier."""
    if type(through) is not int or through <= 0:
        raise ValueError('A positive public event frontier is required')
    run = Path(run).resolve()
    sources, boundary_time = _public_motion_sources(run, through)
    if not sources:
        return {}
    accepted = {}
    records = {}
    turns = list(accepted_actor_inputs(run, through_wall_time=boundary_time))
    for turn in turns:
        accepted[turn['attempt']] = {key: turn[key] for key in ('observation', 'session', 'position', 'time')}
        text = _words(turn['arguments'])
        observation = sources.get(turn['observation'])
        if not text or observation is None or observation['kind'] != 'observation':
            continue
        images = observation['payload'].get('images', {})
        views = [view for view in turn['views']
                 if images.get(view['camera'], {}).get('sha256') == view['source_rgb_sha256']]
        matched = _executed_receipt(sources, observation, turn, accepted)
        if not views or matched is None:
            continue
        before, effect, action_observation = matched
        receipt = effect['id']
        if receipt not in records:
            records[receipt] = {
                'before': before['id'], 'before_sha256': before['sha256'],
                'receipt': receipt, 'receipt_sha256': effect['sha256'],
                'executed_controls': effect['payload']['executed_actions'],
                'execution': effect['payload']['execution'],
                'action_attempt': effect['payload']['call_id'],
                **({'action_observation': action_observation['id'],
                    'action_observation_sha256': action_observation['sha256']}
                   if action_observation['id'] != before['id'] else {}),
                'actor_words': [],
            }
        records[receipt]['actor_words'].append({
            'observation': observation['id'], 'observation_sha256': observation['sha256'],
            'tool': turn['tool'], 'words': text, 'native_attempt': turn['attempt'],
            'native_response': turn['response'], 'input_sha256': turn['input_sha256'], 'views': views,
        })
    if records:
        feedback = attach_prior_feedback(run, sources, turns, records)
        if continuations:
            attach_continuations(sources, turns, records, feedback)
    return records


def read(records, receipt, *, byte_limit=6144, include_continuation=False):
    """Return one entire provenance record within the caller's existing byte budget."""
    if type(byte_limit) is not int or byte_limit <= 0:
        raise ValueError('A positive byte limit is required')
    if receipt not in records:
        return None
    record = records[receipt]
    output = {**{key: item for key, item in record.items() if key not in ('prior_planner_feedback', 'continuations')},
              'scope': "Actor wording at the stated public observation. This archive makes no "
                       "claim about physical support, an action's effect, or applicability."}
    if size(output) > byte_limit:
        return None
    if 'prior_planner_feedback' in record:
        combined = {**output, 'prior_planner_feedback': record['prior_planner_feedback']}
        if size(combined) <= byte_limit:
            output = combined
    if include_continuation and len(output['actor_words']) == 1:
        attempt = output['actor_words'][0]['native_attempt']
        window = record.get('continuations', {}).get(attempt)
        if window:
            combined = {**output, 'checked_continuation': window}
            if size(combined) <= byte_limit:
                return combined
    return output


def read_archived(store, frontier, receipt, *, native_attempt=None, byte_limit=6144, include_continuation=False):
    """Retrieve one registered record without granting a physical source read."""
    empty = {'status': 'unavailable', 'receipt': receipt}
    if not isinstance(receipt, str) or not receipt:
        raise ValueError('An exact receipt ID is required')
    if native_attempt is not None and (not isinstance(native_attempt, str) or len(native_attempt) != 32):
        raise ValueError('Use an exact original attempt ID')
    parent = store.db.execute(
        '''SELECT receipt.run, receipt.sequence, chain.id AS chain, chain.sequence AS chain_sequence,
                  chain.sha256 AS chain_sha256
           FROM evidence AS receipt JOIN episode_records AS episode ON episode.run=receipt.run
           JOIN evidence AS chain ON chain.id=episode.chain_ref
           WHERE receipt.id=? AND receipt.kind='receipt' AND chain.kind='episode_chain'
             AND chain.run=receipt.run''', (receipt,),
    ).fetchone()
    if parent is None or not parent['sequence'] < parent['chain_sequence'] <= frontier.get(parent['run'], -1):
        return empty
    records = store.evidence_payload(parent['chain']).get('actor_observations')
    if records is None:
        from .observation_recovery import recovered_records

        records = recovered_records(store, parent['chain'], parent['chain_sha256'])
    if receipt not in records:
        return empty
    record = records[receipt]
    if native_attempt is not None:
        authored = [note for note in record['actor_words'] if note['native_attempt'] == native_attempt]
        if not authored:
            return empty
        records = {receipt: {**record, 'actor_words': authored}}
    result = read(records, receipt, byte_limit=byte_limit, include_continuation=include_continuation)
    if result is None:
        if native_attempt is not None:
            return {'status': 'original_attempt_over_budget', 'receipt': receipt, 'native_attempt': native_attempt}
        return {'status': 'select_original_attempt', 'receipt': receipt,
                'native_attempts': [note['native_attempt'] for note in records[receipt]['actor_words']]}
    return result
