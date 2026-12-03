"""Verify the append-only public reply and the complete explicit-history request."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re

from ..native_usage import add_usage
from .history_formats import HISTORY_FORMATS, history_ledger, history_submission
from .structured_reply import HistoryTransportFailure


def _file(path, expected=None):
    raw = path.read_bytes()
    if expected is not None and sha256(raw).hexdigest() != expected:
        raise ValueError('API archive digest changed')
    return raw


def _ledger(root, wire):
    path = root / history_ledger(wire)
    lines = path.read_text().splitlines() if path.is_file() else []
    return {row['attempt_id']: row for row in map(json.loads, lines)}


def _verified_stream_start(folder, contract, row):
    identity = json.loads(_file(folder/'provider_acceptance.json', row['acceptance_sha256']))
    expected = {
        'attempt_id': row['attempt_id'], 'response_id': row['response_id'],
        'request_id': row['request_id'], 'model': contract['reported_model'],
        'wire_sha256': row['wire_sha256'],
    }
    return (row['accepted_response_id'] == row['response_id']
            and row['provider_response_digest_scope'] == 'sse_data_until_done'
            and all(identity[key] == value for key, value in expected.items())
            and re.fullmatch(r'[a-f0-9]{64}', identity['initial_data_sha256']) is not None)


def _committed_turn(root, backend, wire, row):
    attempt = row['attempt_id']
    if row['state'] != 'turn_complete' or not re.fullmatch(r'[a-f0-9]{32}', attempt):
        return None
    folder = root / wire.ARCHIVE / attempt
    try:
        invocation = json.loads(_file(folder/'invocation.json'))
        contract = json.loads(_file(root / (wire.ARCHIVE + '_role_contract.json'), invocation['role_contract_sha256']))
        proof = json.loads(_file(folder/'host_reply_committed.json'))
        if (contract['transport'] != backend or contract['protocol_headers'] != wire.HEADERS
                or contract['role'] != row['role'] or contract['model'] != row['model']
                or invocation['session_id'] != row['session_id'] or invocation['request_sha256'] != row['wire_sha256']
                or invocation['body_bytes'] != row['body_bytes']
                or proof['attempt_id'] != attempt or proof['response_id'] != row['response_id']):
            return None
        metadata = json.loads(_file(folder/'response_metadata.json', proof['metadata_sha256']))
        if metadata['state'] != 'provider_complete' or {
                **metadata, 'state': 'turn_complete'} != {k: row[k] for k in metadata}:
            return None
        if contract.get('inline_stream') and not _verified_stream_start(folder, contract, row):
            return None
        inputs = folder/'input'
        manifest = json.loads(_file(inputs/'image_manifest.json', invocation['image_manifest_sha256']))
        schema = json.loads(_file(inputs/'schema.json', invocation['schema_sha256']))
        prompt = _file(inputs/'prompt.txt', invocation['prompt_sha256'])
        public = json.loads(_file(folder/'provider_public_response.json', row['public_response_sha256']))
        allowed = ([tool['function']['name'] for tool in schema] if contract.get('native_tool_calls')
                   else schema['properties']['tool']['enum'])
        reply, assistant = wire.host_reply(public, contract, allowed, attempt, row['usage'])
        if (public['id'] != row['response_id'] or public['model'] != row['reported_model']
                or wire.output_types(public) != row['output_types']
                or proof['host_reply_sha256'] != row['host_reply_sha256']
                or proof['delivery_sha256'] != row['delivery_sha256']
                or json.loads(_file(folder/'visible_response.json', proof['host_reply_sha256'])) != reply):
            return None
        delivery = json.loads(_file(folder/'delivery.json', proof['delivery_sha256']))
        expected = {'native_attempt_id': attempt, 'native_session_id': row['session_id'],
                    'provider_response_id': row['response_id'], 'wire_sha256': row['wire_sha256'],
                    'provider_response_sha256': row['provider_response_sha256'],
                    'input_sha256': invocation['prompt_sha256'], 'manifest_sha256': invocation['image_manifest_sha256']}
        if (any(delivery[key] != value for key, value in expected.items())
                or delivery.get('image_history_cutoff') != invocation.get('image_history_cutoff')
                or delivery.get('host_json_compaction') != invocation.get('host_json_compaction')
                or delivery['views'] != [{k: v for k, v in entry.items() if k != 'path'} for entry in manifest]):
            return None
        return invocation, contract, inputs, prompt, schema, manifest, reply, assistant
    except (OSError, ValueError, TypeError, KeyError, IndexError, HistoryTransportFailure):
        return None


def verified_history_inputs(root, backend, *, through_wall_time=float('inf'), role='policy'):
    """Yield committed turns whose entire explicit public history rebuilds the submitted bytes."""
    root = Path(root)
    wire = HISTORY_FORMATS[backend]
    states = {}
    unusable = set()
    seen = set()
    for position, row in enumerate(_ledger(root, wire).values()):
        if row['role'] != role or row['time'] > through_wall_time or row['session_id'] in unusable:
            continue
        session = row['session_id']
        confirmed = _committed_turn(root, backend, wire, row)
        if confirmed is None or row['response_id'] in seen:
            unusable.add(session)
            continue
        invoke, contract, inputs, prompt, schema, images, reply, assistant = confirmed
        previous, history, count, cutoff = states.get(session, (None, [], 0, None))
        try:
            if invoke['previous_host_attempt'] != previous:
                raise ValueError('Archived predecessor differs')
            parsed = json.loads(prompt)
            receipts = [message.get('tool_call_id') for message in parsed['conversation']
                        if message.get('role') == 'tool']
            if receipts != ([previous] if previous else []):
                raise ValueError('Archived host receipt differs')
            digests = list(dict.fromkeys(view['sha256'] for view in images))
            if digests != invoke['image_sha256s'] or any(
                    not re.fullmatch(r'[a-f0-9]{64}', digest) for digest in digests):
                raise ValueError('Archived image sequence differs')
            media = [root/f'{role}_workspace'/'images'/f'{digest}.jpg' for digest in digests]
            instructions = _file(inputs/'instructions.txt', invoke['instructions_sha256']).decode()
            submission = history_submission(
                wire, contract, instructions, schema, prompt.decode(), media, history, count, cutoff,
            )
            body, count, cutoff = submission.body, submission.image_count, submission.image_cutoff
            byte_limit, image_limit = contract['max_request_bytes'], contract['max_request_images']
            if (sha256(body).hexdigest() != row['wire_sha256'] or len(body) != invoke['body_bytes']
                    or (byte_limit is not None and len(body) > byte_limit) or count != invoke['submitted_images']
                    or cutoff != invoke.get('image_history_cutoff')
                    or submission.host_json_compaction != invoke.get('host_json_compaction')
                    or (image_limit is not None and count > image_limit)):
                raise ValueError('Wire bytes differ after replay')
        except (OSError, ValueError, TypeError, KeyError, IndexError, HistoryTransportFailure):
            unusable.add(session)
            continue
        history = submission.history
        history.extend((submission.user, assistant))
        if cutoff is not None:
            row = {**row, 'image_history_cutoff': cutoff,
                   'session_turn': sum(message['role'] == 'user' for message in history)}
        if submission.host_json_compaction is not None:
            row = {**row, 'host_json_compaction': submission.host_json_compaction}
        states[session] = (row['attempt_id'], history, count, cutoff)
        seen.add(row['response_id'])
        yield position, row, parsed, invoke['prompt_sha256'], images, reply


def summarize_history_role(root, backend, role, model, effort, charged):
    root = Path(root)
    wire = HISTORY_FORMATS[backend]
    rows = _ledger(root, wire)
    total, seen, issues = {}, set(), []
    accepted = failed = completed = 0
    for attempt, row in rows.items():
        response = row.get('response_id')
        failed += row['state'] == 'turn_failed'
        completed += row['state'] in ('turn_complete', 'turn_rejected', 'provider_complete')
        committed = _committed_turn(root, backend, wire, row) is not None
        accepted += committed
        if row['state'] == 'turn_complete' and not committed:
            issues.append(attempt)
        if response:
            identity = (row['session_id'], response)
            if identity in seen or row.get('usage') is None:
                issues.append(attempt)
                continue
            seen.add(identity)
            add_usage(total, row['usage'])
        elif row['state'] != 'turn_failed':
            issues.append(attempt)
    if charged != len(rows):
        issues.append('reserved_calls_and_dispatch_ledger_differ')
    return {'transport': backend, 'role': role, 'model': model, 'effort': effort,
            'model_attempts': charged, 'api_requests': len(rows), 'cli_invocations': 0,
            'native_failed_turns': failed, 'structured_responses_accepted': accepted,
            'completed_turns': completed, 'action_responses_accepted': accepted if role == 'policy' else 0,
            'outcome_unknown': max(charged, len(rows)) - failed - accepted,
            'captured_metadata_consistent': bool(seen) and not issues,
            'usage_issues': issues, 'usage_reported': total, 'reported_native_responses': len(seen),
            'usage_scope': 'provider_response_usage_deduplicated_by_session_and_response'}
