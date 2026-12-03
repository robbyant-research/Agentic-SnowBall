"""Read structured public replies from a recorded native tool turn."""

from dataclasses import dataclass
from hashlib import sha256
import json


@dataclass(frozen=True)
class ToolTurn:
    attempt: str
    session: str
    input_sha256: str
    conversation: tuple[dict, ...]
    tool: str
    arguments: dict
    observation: str | None = None
    argument_rejection: str | None = None


def from_reply(attempt, session, digest, prompt, reply):
    call, = reply['choices'][0]['message']['tool_calls']
    function = call['function']
    if call['id'] != attempt or not isinstance(function['arguments'], str):
        raise ValueError('The visible tool does not belong to its native turn')
    rejection = None
    try:
        args = json.loads(function['arguments'])
    except json.JSONDecodeError as error:
        args, rejection = {}, str(error)
    if not isinstance(args, dict):
        raise ValueError('The visible tool does not belong to its native turn')
    readout = prompt.get('current_readout', {})
    if not isinstance(readout, dict):
        raise ValueError('Invalid current readout in the accepted input')
    return ToolTurn(attempt, session, digest, tuple(prompt['conversation']), function['name'], args,
                    readout.get('current_observation_id'), rejection)


def from_files(folder, attempt, session, reply):
    raw = (folder / 'input/prompt.txt').read_bytes()
    return from_reply(attempt, session, sha256(raw).hexdigest(), json.loads(raw), reply)


def matches_cli_reply(folder, thread, expected):
    session = None
    completed = 0
    final = None
    with (folder / 'events.jsonl').open() as stream:
        for line in stream:
            event = json.loads(line)
            if event['type'] == 'thread.started':
                session = event['thread_id']
            elif event['type'] == 'turn.failed':
                return False
            elif event['type'] == 'turn.completed':
                completed += 1
            elif event['type'] == 'item.completed' and not completed:
                item = event['item']
                if item['type'] == 'agent_message':
                    final = item['text']
    return session == thread and completed == 1 and final is not None and json.loads(final) == expected


def verified_cli_turn(root, attempt, session):
    folder = root / 'cli' / attempt
    summary = json.loads((folder / 'native_summary.json').read_bytes())
    if (summary['thread_id'] != session or summary['completed_turns'] != 1
            or summary['failed_turns'] or summary['malformed_event_lines']
            or summary['unexpected_item_types']):
        raise ValueError('Incomplete CLI turn')
    reply = json.loads((folder / 'visible_response.json').read_bytes())
    final = json.loads((folder / 'final.json').read_bytes())
    turn = from_files(folder, attempt, session, reply)
    if turn.argument_rejection is None:
        arguments_match = turn.arguments == json.loads(final['arguments_json'])
    else:
        call, = reply['choices'][0]['message']['tool_calls']
        arguments_match = call['function']['arguments'] == final['arguments_json']
    if (reply['id'] != f'codex:{session}:{attempt}' or turn.tool != final['tool']
            or not arguments_match
            or not matches_cli_reply(folder, session, final)):
        raise ValueError('The CLI reply differs from its native completion')
    return turn
