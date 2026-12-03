"""Preserve a controller's own public completion statement and its provenance."""

import hashlib
import json
import re

from ..information import text_available
from ..model_accounting import attempt_archive, run_transport
from ..transport.history_formats import HISTORY_FORMATS


def _json(path):
    return json.loads(path.read_bytes())


def _accepted_input(root, ledger, directory, row, digest):
    backend = run_transport(root)
    if backend in HISTORY_FORMATS:
        from ..transport.history_archive import verified_history_inputs

        for _, accepted, _, prompt_hash, _, _ in verified_history_inputs(
                root, backend, through_wall_time=row['time']):
            if accepted['attempt_id'] == row['attempt_id']:
                return accepted['response_id'] == row['response_id'] and prompt_hash == digest
        return False
    if ledger.name == 'api_calls.jsonl':
        from ..transport.responses_archive import verified_host_commit, verified_request_archive

        return verified_host_commit(root, row) and verified_request_archive(root, row['attempt_id'])
    if ledger.name == 'responses_calls.jsonl':
        request = _json(directory / 'request.json')
        acceptance = _json(directory / 'response_acceptance.json')
        delivery = _json(directory / 'delivery.json')
        receipt = _json(directory / 'response_metadata.json')
        return (
            receipt['status'] == 'completed'
            and row['response_id'] == acceptance['response_id'] == receipt['response_id'] == delivery['response_id']
            and row['attempt_id'] == request['attempt_id'] == delivery['native_attempt_id']
            and row['thread_id'] == request['session_id'] == delivery['native_session_id']
            and digest == request['input_sha256'] == delivery['input_sha256']
            and request['request_sha256'] == delivery['request_sha256']
            and request['manifest_sha256'] == delivery['manifest_sha256']
            == hashlib.sha256((directory / 'input/image_manifest.json').read_bytes()).hexdigest()
        )
    from ..automatic_delivery import retained_planning_statement
    from ..native_usage import read_rollout_usage

    summary = _json(directory / 'native_summary.json')
    if (summary['thread_id'] != row['thread_id'] or summary['completed_turns'] != 1
            or summary['failed_turns'] or summary['malformed_event_lines'] or summary['unexpected_item_types']):
        return False
    proof = {'inputs': {digest}}
    read_rollout_usage(directory / 'native_rollout.jsonl', context_proof=proof)
    return bool(retained_planning_statement(proof, row['thread_id'], digest, digest))


def _finish_reply(root, attempt, observation):
    if not isinstance(attempt, str) or re.fullmatch(r'[a-f0-9]{32}', attempt) is None:
        return None
    try:
        ledger, archive = attempt_archive(root, run_transport(root))
        row = None
        with ledger.open() as stream:
            for line in stream:
                entry = json.loads(line)
                if isinstance(entry, dict) and entry.get('attempt_id') == attempt:
                    row = entry
        if not row or (row.get('state'), row.get('role')) != ('turn_complete', 'policy'):
            return None
        directory = archive / attempt
        prompt = (directory / 'input/prompt.txt').read_bytes()
        digest = hashlib.sha256(prompt).hexdigest()
        if (json.loads(prompt)['current_readout']['current_observation_id'] != observation
                or not _accepted_input(root, ledger, directory, row, digest)):
            return None
        reply = _json(directory / 'visible_response.json')
        choice, = reply['choices']
        call, = choice['message']['tool_calls']
        function = call['function']
        if call['id'] != attempt or function['name'] != 'finish_task':
            return None
        args = function['arguments']
        args = json.loads(args) if isinstance(args, str) else args
        if ledger.name == 'cli_calls.jsonl':
            from ..transport.accepted_actor_inputs import _native_cli_reply

            final = _json(directory / 'final.json')
            if (reply['id'] != f"codex:{row['thread_id']}:{attempt}" or final['tool'] != 'finish_task'
                    or json.loads(final['arguments_json']) != args
                    or not _native_cli_reply(directory, row['thread_id'], final)):
                return None
        elif reply['id'] != row['response_id']:
            return None
        return args, digest
    except (OSError, ValueError, TypeError, KeyError):
        return None


def from_completed_receipt(session, sources):
    """Bind authored wording to the registered observation used to declare completion."""
    last = session.last_receipt
    after = session.current_observation
    if not last or not after:
        return None
    receipt = last['data']
    trace = (receipt.get('plan') or {}).get('trace') or {}
    step = receipt.get('env_end')
    if (trace.get('tool') != 'finish_task' or receipt.get('policy_stop') is not True
            or receipt.get('execution') != 'complete' or receipt.get('unknown_command') is not None
            or receipt.get('executed_actions') != 0 or type(step) is not int or receipt.get('env_start') != step):
        return None
    by_id = {row['id']: row for row in sources}
    before_id, last_id, after_id = receipt.get('before_observation'), last['id'], after['id']
    before, stop, confirmation = (by_id.get(identifier) for identifier in (before_id, last_id, after_id))
    if (not all((before, stop, confirmation))
            or (before['kind'], stop['kind'], confirmation['kind']) != ('observation', 'receipt', 'observation')
            or not before['sequence'] < stop['sequence'] < confirmation['sequence']):
        return None
    before_payload, after_payload = (json.loads(row['payload']) for row in (before, confirmation))
    if (json.loads(stop['payload']) != receipt or after_payload != after['data']
            or after_payload.get('after_receipt') != last_id
            or any(payload.get('env_step') != step for payload in (before_payload, after_payload))):
        return None
    attempt = receipt.get('call_id')
    native = _finish_reply(session.trace.root, attempt, before_id)
    if native is None:
        return None
    args, digest = native
    if not isinstance(args, dict) or args.get('observation_id') != before_id:
        return None
    conclusion, uncertainty = args.get('conclusion'), args.get('uncertainty')
    if (not isinstance(conclusion, str) or not conclusion.strip() or not isinstance(uncertainty, str)
            or not text_available({'conclusion': conclusion, 'uncertainty': uncertainty})
            or args.get('all_required_conditions_supported') is not True
            or trace.get('arguments') != {**args, 'reason': conclusion}):
        return None
    return {
        'verdict': 'model_declared_complete', 'role': 'primary', 'conclusion': conclusion, 'uncertainty': uncertainty,
        'all_required_conditions_supported': True, 'native_attempt': attempt, 'native_input_sha256': digest,
        'source_observation': before_id, 'stop_receipt': last_id, 'confirmation_observation': after_id,
        'qualification': "The controller's own interpretation at the source observation. "
                         "The confirmation records the zero-control stop.",
    }
