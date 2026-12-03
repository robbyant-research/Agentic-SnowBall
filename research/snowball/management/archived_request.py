"""Verify the public tool transcript of one archived manager request."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

from ..information import model_view
from ..model_accounting import attempt_archive, run_transport
from ..native_usage import read_rollout_usage, retained_user_input
from ..public_events import read_policy_event
from ..transport.archived_turn import from_files, from_reply, verified_cli_turn
from ..transport.history_archive import verified_history_inputs
from ..transport.history_formats import HISTORY_FORMATS, history_ledger
from ..transport.responses_archive import verified_host_commit, verified_request_archive


@dataclass(frozen=True)
class RecordedTurn:
    attempt: str
    session: str
    input_sha256: str
    tool: str
    arguments: dict
    response_id: str
    result: dict | None
    argument_rejection: str | None = None


def _read(path):
    return json.loads(path.read_bytes())


def _request_events(run, identity):
    request = None
    results, publications = [], {}
    through = float('inf')
    with (run / 'events.jsonl').open() as stream:
        for line in stream:
            reference = json.loads(line)
            if reference['visibility'] != 'policy':
                continue
            kind = reference['kind']
            if kind == 'management_request':
                if request is not None:
                    through = read_policy_event(run, reference)['wall_time']
                    break
                if reference['id'] == identity:
                    request = read_policy_event(run, reference)
            elif request is not None and kind == 'manager_tool_result':
                event = read_policy_event(run, reference)
                if event['payload']['request'] != identity:
                    raise ValueError('A manager tool result belongs to another request')
                results.append(event)
            elif request is not None and kind == 'manager_group_publication':
                event = read_policy_event(run, reference)
                publications[event['id']] = event
    if request is None:
        raise ValueError('The public management request was not found')
    return request, results, publications, through


def _manager_archive(run, root):
    ledgers = {
        'cli_calls.jsonl': 'codex_cli',
        'api_calls.jsonl': 'openai_responses',
        'responses_calls.jsonl': 'openai_responses',
        **{history_ledger(wire): backend for backend, wire in HISTORY_FORMATS.items()},
    }
    present = [name for name in ledgers if (root / name).is_file()]
    if len(present) != 1:
        raise ValueError('Expected exactly one native management ledger')
    ledger_name, = present
    transport = ledgers[ledger_name]
    if run_transport(run, 'manager', default=transport) != transport:
        raise ValueError('The manager ledger differs from the recorded transport')
    ledger, archive = attempt_archive(root, transport)
    if ledger.name == 'responses_calls.jsonl':
        raise ValueError('This Responses archive predates verified host replies')
    by_attempt = {}
    with ledger.open() as stream:
        for line in stream:
            row = json.loads(line)
            attempt = row['attempt_id']
            if not re.fullmatch(r'[a-f0-9]{32}', attempt) or row['role'] != 'manager':
                raise ValueError('Invalid attempt or role in the management ledger')
            by_attempt[attempt] = row
    return archive, transport, by_attempt


def _cli_turn(root, folder, row, previous):
    invocation = _read(folder / 'invocation.json')
    attempt, session = row['attempt_id'], row['thread_id']
    if (invocation['role'] != 'manager' or invocation['model'] != row['model']
            or invocation['effort'] != row['effort']
            or invocation['resumed_session_id'] != (previous.session if previous else None)):
        raise ValueError('The archived CLI invocation differs from the ledger')
    turn = verified_cli_turn(root, attempt, session)
    image_slots = {}
    for view in _read(folder / 'input/image_manifest.json'):
        slot, digest = view['attachment'], view['sha256']
        if (type(slot) is not int or not re.fullmatch(r'[a-f0-9]{64}', digest)
                or image_slots.setdefault(slot, digest) != digest):
            raise ValueError('An archived image slot is inconsistent')
    if sorted(image_slots) != list(range(1, invocation['image_count'] + 1)):
        raise ValueError('The image manifest differs from the CLI invocation')
    proof = {'inputs': {turn.input_sha256}, 'image_positions': {turn.input_sha256: image_slots}}
    read_rollout_usage(folder / 'native_rollout.jsonl', context_proof=proof)
    if not retained_user_input(proof, session, turn.input_sha256, require_images=bool(image_slots)):
        raise ValueError('The matching CLI input could not be verified')
    return turn, f'codex:{session}:{attempt}'


def _api_turn(root, folder, row, previous, history):
    attempt, session = row['attempt_id'], row['session_id']
    invocation = _read(folder / 'invocation.json')
    if (invocation['previous_host_attempt'] != (previous.attempt if previous else None)
            or invocation['session_id' if history is not None else 'native_session_id'] != session
            or invocation['request_sha256'] != row['wire_sha256']):
        raise ValueError('The native request predecessor or identity differs')
    if history is not None:
        prompt, digest, reply = history[attempt]
        return from_reply(attempt, session, digest, prompt, reply), row['response_id']
    if (invocation['role'] != 'manager'
            or invocation['previous_response_id'] != (previous.response_id if previous else None)
            or not verified_host_commit(root, row) or not verified_request_archive(root, attempt)):
        raise ValueError('The Responses input or committed reply could not be verified')
    return from_files(folder, attempt, session, _read(folder / 'visible_response.json')), row['response_id']


def _check_input(turn, request, previous):
    conversation = turn.conversation
    receipts = [message for message in conversation if message['role'] == 'tool']
    if previous is None:
        if receipts or not conversation or conversation[0]['role'] != 'user':
            raise ValueError('The native input does not start the public request')
        actual = json.loads(conversation[0]['content'])
        expected = {key: value for key, value in request.items() if key != 'operator_clarifications'}
    else:
        if len(receipts) != 1 or receipts[0]['tool_call_id'] != previous.attempt:
            raise ValueError('The native input does not acknowledge the previous tool')
        actual = json.loads(receipts[0]['content'])
        expected = previous.result
    expected = model_view(expected)
    # Preparation may add its computed packing forecast after the trace event.
    if (request['purpose'] == 'prepare' and isinstance(actual, dict)
            and 'preparation_layouts' not in expected):
        actual = {key: value for key, value in actual.items() if key != 'preparation_layouts'}
    if actual != expected:
        raise ValueError('The native input differs from the public request or previous tool result')


def _publication(turn, event, publications, request):
    result = turn.result or {}
    if (turn.tool != 'publish_materials' or result.get('status') != 'PASS'
            or result.get('complete', True) is not True):
        return None
    publication = publications.get(result.get('publication'))
    if publication is None or publication['sequence'] >= event['sequence']:
        raise ValueError('Completed manager result lacks its matching public publication')
    published = publication['payload']
    if (published.get('purpose') != request['purpose'] or published.get('question') != request['question']
            or result.get('issues') or published.get('issues')
            or any(key not in published or published[key] != value
                   for key, value in result.items() if key != 'publication')):
        raise ValueError('The public publication differs from the recorded manager result')
    return publication['id']


def verify_request(run, request_id, *, management_dir=None, pending_attempt=None):
    """Return recorded manager choices and their public results without executing tools."""
    run = Path(run).resolve()
    request, results, publications, through = _request_events(run, request_id)
    root = run / 'management' if management_dir is None else Path(management_dir).resolve()
    archive, transport, ledger = _manager_archive(run, root)
    by_attempt = {event['payload']['native_call_id']: event for event in results}
    if len(by_attempt) != len(results) or pending_attempt in by_attempt:
        raise ValueError('A native attempt appears more than once in the public transaction')
    attempt_ids = list(by_attempt)
    if pending_attempt is not None:
        attempt_ids.append(pending_attempt)
    if not attempt_ids:
        raise ValueError('The request contains no identified native manager attempt')
    if any(attempt not in ledger or ledger[attempt]['state'] != 'turn_complete' for attempt in attempt_ids):
        raise ValueError('An identified manager attempt lacks a confirmed native completion')
    session_field = 'thread_id' if transport == 'codex_cli' else 'session_id'
    session = ledger[attempt_ids[0]][session_field]
    candidates = [attempt for attempt, row in ledger.items()
                  if row['state'] == 'turn_complete' and row.get(session_field) == session
                  and request['wall_time'] <= row['time'] < through]
    if not session or candidates != attempt_ids:
        raise ValueError('The public transaction does not match one complete native sequence')
    if pending_attempt is not None and any(ledger[pending_attempt]['time'] < row['time'] < through
                                           for row in ledger.values()):
        raise ValueError('Another native attempt follows the proposed pending reply')
    history = None
    if transport in HISTORY_FORMATS:
        history = {row['attempt_id']: (prompt, digest, reply)
                   for _, row, prompt, digest, _, reply in verified_history_inputs(
                       root, transport, role='manager', through_wall_time=ledger[attempt_ids[-1]]['time'])
                   if row['attempt_id'] in by_attempt or row['attempt_id'] == pending_attempt}
    turns, publication_ids = [], []
    reported_publications = set()
    for attempt in attempt_ids:
        folder = archive / attempt
        previous = turns[-1] if turns else None
        if transport == 'codex_cli':
            native, response = _cli_turn(root, folder, ledger[attempt], previous)
        else:
            native, response = _api_turn(root, folder, ledger[attempt], previous, history)
        _check_input(native, request['payload'], previous)
        event = by_attempt.get(attempt)
        payload = event['payload'] if event else None
        if payload is not None and (ledger[attempt]['time'] > event['wall_time']
                                    or (native.tool, native.arguments) != (payload['tool'], payload['arguments'])):
            raise ValueError('A public tool result differs from the verified native choice')
        if native.argument_rejection is not None:
            rejected = {'status': 'NEEDS_WORK', 'reason': native.argument_rejection}
            if payload is None or payload['result'] != rejected:
                raise ValueError('Invalid native arguments lack their matching public rejection')
        turn = RecordedTurn(attempt, session, native.input_sha256, native.tool, native.arguments,
                            response, payload['result'] if payload else None, native.argument_rejection)
        turns.append(turn)
        publication = _publication(turn, event, publications, request['payload'])
        if publication is not None:
            publication_ids.append(publication)
        if turn.tool == 'publish_materials' and turn.result is not None:
            reported_publications.add(turn.result.get('publication'))
    return turns, {
        'request': request['id'], 'purpose': request['payload']['purpose'], 'transport': transport,
        'confirmed_publications': publication_ids,
        'publications_without_public_tool_result': sorted(publications.keys() - reported_publications),
    }


def audit_request(run, request_id, *, management_dir=None, pending_attempt=None):
    """Report exact attempt identities and public tool completion without model contents."""
    turns, report = verify_request(run, request_id, management_dir=management_dir,
                                   pending_attempt=pending_attempt)
    return {**report, 'turns': [
        {'attempt': turn.attempt, 'session': turn.session, 'response_id': turn.response_id,
         'input_sha256': turn.input_sha256, 'tool': turn.tool,
         'public_tool_result': turn.result is not None,
         **({'argument_rejection': turn.argument_rejection} if turn.argument_rejection is not None else {})}
        for turn in turns
    ]}
