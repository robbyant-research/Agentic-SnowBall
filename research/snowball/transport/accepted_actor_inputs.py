"""Recover the RGB observations available to accepted actor turns."""

from hashlib import sha256
import json
from pathlib import Path
import re

from ..automatic_delivery import retained_planning_statement
from ..native_usage import read_rollout_usage
from .archived_turn import matches_cli_reply as _native_cli_reply
from .history_formats import HISTORY_FORMATS, history_ledger
from .responses_archive import verified_host_commit, verified_request_archive


def _read(path):
    return json.loads(path.read_bytes())


def _rows(ledger):
    rows = {}
    for line in ledger.read_text().splitlines():
        row = json.loads(line)
        rows[row['attempt_id']] = row
    return rows.values()


def _image_source(view, attempt):
    return {'camera': view['camera'], 'source_rgb_sha256': view['source_RGB_sha256'],
            'submitted_jpeg_sha256': view['sha256'], 'delivered_in_attempt': attempt,
            **{key: view[key] for key in ('view_kind', 'roi_xyxy') if key in view}}


def _confirmed_files(root, row):
    attempt = row['attempt_id']
    if (re.fullmatch(r'[0-9a-f]{32}', attempt) is None
            or not verified_host_commit(root, row)
            or not verified_request_archive(root, attempt)):
        return None
    directory = root / 'api' / attempt
    invoke = _read(directory / 'invocation.json')
    response = _read(directory / 'provider_public_response.json')
    if (invoke['native_session_id'] != row['session_id']
            or invoke['role'] != 'policy'
            or invoke['request_sha256'] != row['wire_sha256']
            or invoke['previous_response_id'] != response['previous_response_id']
            or response['status'] != 'completed'
            or [item['type'] for item in response['output']] != row['output_types']):
        return None
    return directory, invoke


def _cli_inputs(root, ledger, through_wall_time):
    image_sources = {}
    for position, row in enumerate(_rows(ledger)):
        if row['time'] > through_wall_time or row['role'] != 'policy' or row['state'] != 'turn_complete':
            continue
        attempt, thread = row['attempt_id'], row['thread_id']
        if not re.fullmatch(r'[0-9a-f]{32}', attempt):
            continue
        folder = root / 'cli' / attempt
        try:
            summary = _read(folder / 'native_summary.json')
            if (summary['thread_id'] != thread or summary['completed_turns'] != 1
                    or summary['failed_turns'] or summary['malformed_event_lines']
                    or summary['unexpected_item_types']):
                continue
            reply = _read(folder / 'visible_response.json')
            call, = reply['choices'][0]['message']['tool_calls']
            tool = call['function']['name']
            arguments = json.loads(call['function']['arguments'])
            final = _read(folder / 'final.json')
            if (call['id'] != attempt or reply['id'] != f'codex:{thread}:{attempt}'
                    or final['tool'] != tool or json.loads(final['arguments_json']) != arguments
                    or not isinstance(arguments, dict) or not _native_cli_reply(folder, thread, final)):
                continue
            prompt = (folder / 'input/prompt.txt').read_bytes()
            digest = sha256(prompt).hexdigest()
            observation = json.loads(prompt).get('current_readout', {}).get('current_observation_id')
            manifest = _read(folder / 'input/image_manifest.json')
            fresh = [view for view in manifest if view['temporal_role'] == 'new_observation'
                     and view['observation_id'] == observation]
            prior = (attempt, digest, fresh) if fresh else image_sources.get((thread, observation))
            proof = {'inputs': {digest}}
            if prior:
                proof['inputs'].add(prior[1])
                proof['image_positions'] = {prior[1]: {view['attachment']: view['sha256'] for view in prior[2]}}
            read_rollout_usage(folder / 'native_rollout.jsonl', context_proof=proof)
            if not retained_planning_statement(proof, thread, digest, digest):
                continue
            views = []
            if (prior and retained_planning_statement(proof, thread, digest, prior[1])
                    and proof['user_images'].get(prior[1]) == proof['window']):
                image_sources[(thread, observation)] = prior
                views = [_image_source(view, prior[0]) for view in prior[2]]
        except (OSError, KeyError, TypeError, ValueError, IndexError):
            continue
        yield {'attempt': attempt, 'position': position, 'session': thread, 'response': reply['id'],
               'time': row['time'], 'observation': observation, 'input_sha256': digest,
               'tool': tool, 'arguments': arguments, 'views': views}


def _history_inputs(root, backend, through_wall_time):
    from .history_archive import verified_history_inputs

    views = {}
    for position, row, prompt, digest, manifest, reply in verified_history_inputs(
            root, backend, through_wall_time=through_wall_time):
        session, attempt = row['session_id'], row['attempt_id']
        observation = (prompt.get('current_readout') or {}).get('current_observation_id')
        cutoff = row.get('image_history_cutoff', 0)
        for view in manifest:
            if view['temporal_role'] == 'new_observation':
                views.setdefault((session, view['observation_id']), {})[view['camera']] = (
                    row.get('session_turn', 1), _image_source(view, attempt),
                )
        call, = reply['choices'][0]['message']['tool_calls']
        try:
            arguments = json.loads(call['function']['arguments'])
        except ValueError:
            continue
        yield {'attempt': attempt, 'position': position, 'session': session, 'response': row['response_id'],
               'time': row['time'], 'observation': observation, 'input_sha256': digest,
               'tool': call['function']['name'], 'arguments': arguments,
               'views': tuple(source for supplied_at, source in views.get((session, observation), {}).values()
                              if supplied_at > cutoff)}


def accepted_actor_inputs(root, *, through_wall_time):
    """Yield only locally attested public requests before the supplied boundary.

    A missing link or a reported compaction clears inherited images. A later
    independently verified request can establish a new delivery.
    """
    root = Path(root)
    ledger = root / 'api_calls.jsonl'
    cli = root / 'cli_calls.jsonl'
    history = [backend for backend, wire in HISTORY_FORMATS.items() if (root / history_ledger(wire)).exists()]
    if history:
        if len(history) == 1 and not any(p.exists() for p in (ledger, cli, root / 'responses_calls.jsonl')):
            yield from _history_inputs(root, history[0], through_wall_time)
        return
    if cli.is_file() and not ledger.exists() and not (root / 'responses_calls.jsonl').exists():
        yield from _cli_inputs(root, cli, through_wall_time)
        return
    if not ledger.is_file() or cli.exists() or (root / 'responses_calls.jsonl').exists():
        return
    images = {}
    previous = None
    for position, row in enumerate(_rows(ledger)):
        if row['time'] > through_wall_time or row['role'] != 'policy':
            continue
        if row['state'] != 'turn_complete':
            previous = None
            images.clear()
            continue
        try:
            confirmed = _confirmed_files(root, row)
            if confirmed is None:
                previous = None
                images.clear()
                continue
            directory, invoke = confirmed
            session = row['session_id']
            attempt = row['attempt_id']
            if previous != (session, invoke['previous_host_attempt'], invoke['previous_response_id']):
                images.clear()
            previous = (session, attempt, row['response_id'])
            compacted = 'compaction' in row['output_types']
            if compacted:
                images.clear()
            else:
                for view in _read(directory / 'input/image_manifest.json'):
                    if view['temporal_role'] == 'new_observation':
                        images.setdefault(view['observation_id'], {})[view['camera']] = _image_source(view, attempt)
            prompt = (directory / 'input/prompt.txt').read_bytes()
            observation = json.loads(prompt).get('current_readout', {}).get('current_observation_id')
            call, = _read(directory / 'visible_response.json')['choices'][0]['message']['tool_calls']
            if call['id'] != attempt:
                raise ValueError('Public tool identity differs from its accepted attempt')
            tool = call['function']
            arguments = json.loads(tool['arguments'])
            if not isinstance(arguments, dict):
                raise ValueError('Public tool arguments must be an object')
        except (OSError, KeyError, TypeError, ValueError):
            previous = None
            images.clear()
            continue
        yield {
            'attempt': attempt, 'position': position, 'session': session, 'response': row['response_id'],
            'time': row['time'], 'observation': observation, 'input_sha256': sha256(prompt).hexdigest(),
            'tool': tool['name'], 'arguments': arguments, 'views': tuple(images.get(observation, {}).values()),
        }
