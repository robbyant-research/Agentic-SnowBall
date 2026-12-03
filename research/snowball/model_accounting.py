"""Locate and reconcile the actual model transport's attempt evidence."""
import json
from pathlib import Path

from .native_usage import add_usage
from .transport.history_formats import HISTORY_FORMATS, history_ledger
from .transport.providers import model_attempts as call_count


def attempt_archive(root, transport):
    root = Path(root)
    if transport == 'openai_responses':
        current = root / 'api_calls.jsonl'
        background = root / 'responses_calls.jsonl'
        if current.is_file():
            if background.is_file():
                raise ValueError('Multiple Responses ledgers for the same model role')
            return current, root / 'api'
        return root / 'responses_calls.jsonl', root / 'responses'
    if transport in HISTORY_FORMATS:
        wire = HISTORY_FORMATS[transport]
        return root / history_ledger(wire), root / wire.ARCHIVE
    return root / 'cli_calls.jsonl', root / 'cli'


def run_transport(root, role='primary', default='codex_cli'):
    path = Path(root) / 'manifest.json'
    if not path.is_file():
        return default
    manifest = json.loads(path.read_text())
    if role == 'manager' and 'manager_transport' in manifest:
        return manifest['manager_transport']
    return manifest.get('transport', default)


def archived_attempts(root, transport):
    ledger, archive = attempt_archive(root, transport)
    inputs = [
        {'instructions': str(path / 'input/instructions.txt'),
         'prompt': str(path / 'input/prompt.txt')}
        for path in sorted(archive.glob('*'))
        if (path / 'input/instructions.txt').is_file()
    ]
    sessions = {}
    responses = set()
    session_key = 'session_id' if ledger.name == 'api_calls.jsonl' or transport in HISTORY_FORMATS else 'thread_id'
    for line in ledger.read_text().splitlines() if ledger.is_file() else ():
        row = json.loads(line)
        session = row.get(session_key)
        if not session or not isinstance(row.get('usage'), dict):
            continue
        if transport != 'codex_cli':
            identity = (session, row['response_id'])
            if identity not in responses:
                responses.add(identity)
                add_usage(sessions.setdefault(session, {}), row['usage'])
        else:
            sessions[session] = row['usage']
    return inputs, sessions
