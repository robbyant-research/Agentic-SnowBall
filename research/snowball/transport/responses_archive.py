"""Verify archived Responses requests, committed tools, and reported usage."""

import hashlib
import json
from pathlib import Path

from ..native_usage import add_usage
from .providers import ModelSettings
from .response_readback import valid_response_id
from .responses_wire import ResponsesFailure, encode_payload, parse_visible_tool, response_payload


def verified_response_acceptance(root, row):
    """Return the durable POST identity for the original attempt if it reconciles."""
    try:
        folder = Path(root) / 'api' / row['attempt_id']
        raw = (folder / 'response_acceptance.json').read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['acceptance_sha256']:
            return None
        receipt = json.loads(raw)
        invoke = json.loads((folder / 'invocation.json').read_text())
        streaming = invoke.get('background') is True or invoke.get('inline_stream') is True
        if (not streaming
                or not valid_response_id(receipt['response_id'])
                or receipt['endpoint'] != invoke['endpoint'] or receipt['session_id'] != invoke['native_session_id']
                or receipt['wire_sha256'] != invoke['request_sha256']):
            return None
        if invoke.get('inline_stream') is True and receipt.get('mode') != 'inline_stream':
            return None
        fields = ('attempt_id', 'session_id', 'response_id', 'request_id', 'http_status', 'wire_sha256')
        if all(receipt[key] == row[key] for key in fields):
            return receipt
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return None


def _verified_inline_terminal(folder, row, metadata):
    raw = (folder/'response_stream_terminal.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != row.get('stream_terminal_sha256'):
        return False
    proof = json.loads(raw)
    fields = ('attempt_id', 'session_id', 'response_id', 'wire_sha256', 'acceptance_sha256')
    return (proof['event'] == 'response.completed'
            and all(proof[key] == row[key] for key in fields)
            and proof['response_sha256'] == metadata['provider_response_sha256'] == row['provider_response_sha256']
            and row['stream_terminal_sha256'] == metadata['stream_terminal_sha256'])


def verified_background_failure(root, row):
    """Verify an accepted response's failed readback without inspecting opaque items."""
    if row.get('state') != 'turn_failed' or row.get('failure_source') != 'background_readback':
        return False
    receipt = verified_response_acceptance(root, row)
    if receipt is None or receipt.get('mode') == 'inline_stream':
        return False
    try:
        folder = Path(root) / 'api' / row['attempt_id']
        raw = (folder / 'provider_public_response.json').read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['public_response_sha256']:
            return False
        provider = json.loads(raw)
        if (row['response_status'] != 'failed' or provider['status'] != 'failed' or provider['output'] != []
                or provider['id'] != row['response_id'] or provider['previous_response_id'] != row['previous_response_id']
                or provider['error'] != row['provider_error'] or not provider['error']['code']
                or row['readback_http_status'] != 200 or (folder / 'host_reply_committed.json').exists()):
            return False
        with (folder / 'response_retrieval.jsonl').open() as stream:
            return any(event['state'] == 'retrieval_received' and event.get('status') == 'failed'
                       and event['response_id'] == row['response_id'] and event.get('http_status') == 200
                       and event.get('request_id') == row['readback_request_id'] for event in map(json.loads, stream))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def verified_host_commit(root, row):
    if row.get('state') != 'turn_complete':
        return False
    folder = Path(root)/'api'/row['attempt_id']
    try:
        proof = json.loads((folder/'host_reply_committed.json').read_text())
        if proof['attempt_id'] != row['attempt_id'] or proof['response_id'] != row['response_id']:
            return False
        for name, key in (
            ('response_metadata.json','metadata_sha256'), ('delivery.json','delivery_sha256'),
            ('visible_response.json','host_reply_sha256'),
        ):
            if hashlib.sha256((folder/name).read_bytes()).hexdigest() != proof[key]:
                return False
        metadata = json.loads((folder/'response_metadata.json').read_text())
        if ('acceptance_sha256' in metadata or 'acceptance_sha256' in row
                or (folder/'response_acceptance.json').is_file()):
            if metadata.get('acceptance_sha256') != row.get('acceptance_sha256'):
                return False
            if verified_response_acceptance(root, row) is None:
                return False
        invoke = json.loads((folder/'invocation.json').read_bytes())
        if invoke.get('inline_stream') is True and not _verified_inline_terminal(folder, row, metadata):
            return False
        archived = (
            (folder/'provider_public_response.json', row['public_response_sha256']),
            (folder/'input/image_manifest.json', json.loads((folder/'delivery.json').read_text())['manifest_sha256']),
        )
        if any(hashlib.sha256(path.read_bytes()).hexdigest() != expected for path, expected in archived):
            return False
        schema = json.loads((folder/'input/schema.json').read_text())
        provider = json.loads((folder/'provider_public_response.json').read_text())
        reply = json.loads((folder/'visible_response.json').read_text())
        name, arguments = parse_visible_tool(provider, schema['properties']['tool']['enum'])
        calls = reply['choices'][0]['message']['tool_calls']
        if provider['id'] != reply['id'] or provider['id'] != row['response_id'] or calls != [{
            'id': row['attempt_id'], 'type': 'function', 'function': {'name': name, 'arguments': arguments},
        }]:
            return False
        return all(proof[key] == row[key] for key in ('delivery_sha256','host_reply_sha256'))
    except (OSError, ValueError, KeyError, TypeError, IndexError, ResponsesFailure):
        return False


def verified_request_archive(root, attempt):
    """Rebuild a recorded POST from its prompt, schema and ordered JPEG digests."""
    root = Path(root)
    folder = root / 'api' / attempt
    try:
        invoke = json.loads((folder/'invocation.json').read_text())
        if 'role_contract_sha256' in invoke:
            contract = (root/'api_role_contract.json').read_bytes()
            if hashlib.sha256(contract).hexdigest() != invoke['role_contract_sha256']:
                return False
            settings_record = json.loads(contract)
            settings_record.pop('allowance')
            if any(invoke.get(key) != value for key, value in settings_record.items()):
                return False
        role = invoke['role']
        if role not in ('policy', 'manager'):
            return False
        files = folder / 'input'
        prompt = (files/'prompt.txt').read_bytes()
        manifest = (files/'image_manifest.json').read_bytes()
        if (hashlib.sha256(prompt).hexdigest() != invoke['prompt_sha256']
                or hashlib.sha256(manifest).hexdigest() != invoke['image_manifest_sha256']):
            return False
        digests = list(dict.fromkeys(row['sha256'] for row in json.loads(manifest)))
        if digests != invoke['image_sha256s'] or any(
                len(digest) != 64 or not all(c in '0123456789abcdef' for c in digest) for digest in digests):
            return False
        background, inline = invoke.get('background', False), invoke.get('inline_stream', False)
        if type(background) is not bool or type(inline) is not bool or (background and inline):
            return False
        settings = ModelSettings(
            'openai_responses', invoke['model'], invoke['effort'], invoke['requested_service_tier'],
            compact_threshold=invoke['compact_threshold'], max_output_tokens=invoke['max_output_tokens'],
            background=background, inline_stream=inline,
        )
        body = encode_payload(response_payload(
            settings, prompt=prompt.decode(), instructions=(files/'instructions.txt').read_bytes().decode(),
            schema=json.loads((files/'schema.json').read_text()),
            images=[root/f'{role}_workspace/images/{digest}.jpg' for digest in digests],
            previous_response_id=invoke['previous_response_id'],
        ))
        return hashlib.sha256(body).hexdigest() == invoke['request_sha256']
    except (OSError, ValueError, KeyError, TypeError, ResponsesFailure):
        return False


def summarize_api_role(root, *, role, model, effort):
    """Count each charged request and each reported response independently."""
    path = Path(root) / 'api_calls.jsonl'
    rows = (json.loads(line) for line in path.read_text().splitlines()) if path.exists() else ()
    attempts = {row['attempt_id']: row for row in rows}
    total, seen = {}, set()
    issues = []
    failed = 0
    for attempt, row in attempts.items():
        if row['state'] == 'turn_failed':
            if row.get('failure_source') == 'background_readback' and not verified_background_failure(root, row):
                issues.append(attempt)
            else:
                failed += 1
        response = row.get('response_id')
        if response:
            key = (row['session_id'], response)
            if key in seen or not row.get('usage'):
                issues.append(attempt)
                continue
            seen.add(key)
            add_usage(total, row['usage'])
        elif row['state'] != 'turn_failed':
            issues.append(attempt)
    accepted = sum(verified_host_commit(root,row) for row in attempts.values())
    return {
        'transport': 'openai_responses', 'role': role, 'model': model, 'effort': effort,
        'model_attempts': len(attempts), 'api_requests': len(attempts), 'cli_invocations': 0,
        'native_failed_turns': failed, 'structured_responses_accepted': accepted,
        'completed_turns': sum(row['state'] in ('turn_complete', 'turn_rejected', 'provider_complete')
                               for row in attempts.values()),
        'action_responses_accepted': accepted if role == 'policy' else 0,
        'outcome_unknown': len(attempts) - failed - accepted,
        'captured_metadata_consistent': bool(seen) and not issues,
        'usage_issues': list(dict.fromkeys(issues)), 'usage_reported': total, 'reported_native_responses': len(seen),
        'usage_scope': 'provider_response_usage_deduplicated_by_session_and_response',
    }
