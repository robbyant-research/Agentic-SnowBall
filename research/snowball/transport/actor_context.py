"""Read the verified public inputs and visible tools in a native actor context."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re

from ..automatic_delivery import retained_planning_statement
from ..native_usage import read_rollout_usage
from .accepted_actor_inputs import _confirmed_files
from .archived_turn import ToolTurn as ActorTurn
from .archived_turn import from_files as _file_turn
from .archived_turn import from_reply as _turn
from .archived_turn import verified_cli_turn as _verified_cli_turn
from .history_archive import verified_history_inputs
from .history_formats import HISTORY_FORMATS, history_ledger


def _json(path):
    return json.loads(path.read_bytes())


def _ledger(path):
    rows = {}
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        rows[row['attempt_id']] = row
    return rows


def _responses(root, ledger, attempt):
    rows = _ledger(ledger)
    row = rows[attempt]
    session = row['session_id']
    result, seen = [], set()
    while row is not None:
        identifier = row['attempt_id']
        if (identifier in seen or row['state'] != 'turn_complete'
                or row['role'] != 'policy' or row['session_id'] != session):
            return ()
        seen.add(identifier)
        value = _confirmed_files(root, row)
        if value is None:
            return ()
        folder, invoke = value
        if 'compaction' in row['output_types']:
            break
        reply = _json(folder/'visible_response.json')
        if reply['id'] != row['response_id']:
            return ()
        result.append(_file_turn(folder, identifier, session, reply))
        parent = invoke['previous_host_attempt']
        row = rows[parent] if parent is not None else None
        if (row['response_id'] if row else None) != invoke['previous_response_id']:
            return ()
    return tuple(reversed(result))


def _explicit(root, backend, ledger, attempt):
    boundary = _ledger(ledger)[attempt]
    if boundary['role'] != 'policy' or boundary['state'] != 'turn_complete':
        return ()
    session = boundary['session_id']
    result = []
    for _, row, prompt, digest, _, reply in verified_history_inputs(
            root, backend, through_wall_time=boundary['time']):
        if row['session_id'] != session:
            continue
        result.append(_turn(row['attempt_id'], session, digest, prompt, reply))
        if row['attempt_id'] == attempt:
            return tuple(result)
    return ()


def _cli(root, ledger, attempt):
    rows = _ledger(ledger)
    boundary = rows[attempt]
    session = boundary['thread_id']
    if boundary['state'] != 'turn_complete' or boundary['role'] != 'policy':
        return ()
    preceding = []
    for key, row in rows.items():
        if row['role'] == 'policy' and row.get('thread_id') == session and row['state'] == 'turn_complete':
            if re.fullmatch(r'[0-9a-f]{32}', key) is None:
                return ()
            preceding.append((key, sha256((root/'cli'/key/'input/prompt.txt').read_bytes()).hexdigest()))
        if key == attempt:
            break
    proof = {'inputs': {digest for _, digest in preceding}}
    read_rollout_usage(root/'cli'/attempt/'native_rollout.jsonl', context_proof=proof)
    current_digest = preceding[-1][1]
    return tuple(_verified_cli_turn(root, key, session) for key, digest in preceding
                 if retained_planning_statement(proof, session, current_digest, digest))


def accepted_actor_context(root, attempt):
    """Return public turns still in the requested actor turn's verified context.

    A missing link, foreign transport, failed turn or ambiguous local ledger grants
    no authority to historical material. Explicit-history media can have a
    shorter lifetime than the text retained here.
    """
    if not isinstance(attempt, str) or re.fullmatch(r'[0-9a-f]{32}', attempt) is None:
        return ()
    root = Path(root)
    backends = {'openai_responses': 'api_calls.jsonl', 'codex_cli': 'cli_calls.jsonl'}
    backends.update({name: history_ledger(wire) for name, wire in HISTORY_FORMATS.items()})
    ledgers = [(name, root/filename) for name, filename in backends.items()
               if (root/filename).is_file()]
    if len(ledgers) != 1 or (root/'responses_calls.jsonl').exists():
        return ()
    backend, ledger = ledgers[0]
    try:
        if backend == 'openai_responses':
            return _responses(root, ledger, attempt)
        if backend == 'codex_cli':
            return _cli(root, ledger, attempt)
        return _explicit(root, backend, ledger, attempt)
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return ()
