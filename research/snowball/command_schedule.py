"""Summarize accepted command targets from an exact public action receipt."""
from __future__ import annotations

from hashlib import sha256
from itertools import groupby
import json
import math
from pathlib import Path

from .information import model_view
from .public_events import read_policy_event


def _local_sequence(run, reference):
    prefix = f'{run.name}:e'
    if not isinstance(reference, str) or not reference.startswith(prefix):
        raise ValueError('Command belongs to a different run')
    suffix = reference[len(prefix):]
    if not suffix.isascii() or not suffix.isdecimal():
        raise ValueError('Invalid public command event ID')
    return int(suffix)


def _command_events(run, references, *, first, through):
    commands, accepted = {}, {}
    with (run / 'events.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            ref = json.loads(line)
            if ref['sequence'] >= through:
                break
            if ref['sequence'] < first or ref['visibility'] != 'policy':
                continue
            if ref['kind'] == 'command' and ref['id'] in references:
                if ref['id'] in commands:
                    raise ValueError('Duplicate public command')
                commands[ref['id']] = read_policy_event(run, ref)
            elif ref['kind'] == 'command_receipt':
                acknowledgment = read_policy_event(run, ref)
                command = acknowledgment['payload']['command']
                if command in references:
                    if command in accepted:
                        raise ValueError('Duplicate public command receipt')
                    accepted[command] = acknowledgment
    return commands, accepted


def _confirmed_targets(run, source):
    receipt = source['payload']
    count, start, end = (receipt[key] for key in ('executed_actions', 'env_start', 'env_end'))
    references = receipt['command_refs']
    unknown = receipt.get('unknown_command')
    has_unknown = unknown is not None
    if (type(count) is not int or count <= 0 or type(start) is not int or type(end) is not int
            or not isinstance(references, list) or len(references) != count + has_unknown
            or (has_unknown and unknown != references[-1])
            or end - start not in range(count, count + 1 + has_unknown)):
        raise ValueError('Receipt does not identify a confirmed command prefix')
    sequences = [_local_sequence(run, ref) for ref in references]
    through = source['sequence']
    if sequences != sorted(set(sequences)) or sequences[-1] >= through:
        raise ValueError('Command order falls outside its receipt')
    commands, accepted = _command_events(run, set(references), first=sequences[0], through=through)
    if commands.keys() != set(references) or accepted.keys() != set(references[:count]):
        raise ValueError('Command archive does not match the confirmed prefix')

    proof = sha256(bytes.fromhex(source['sha256']))
    targets = []
    for index, reference in enumerate(references):
        command = commands[reference]
        payload = command['payload']
        if (command['sequence'] != sequences[index] or payload['index'] != index
                or payload['intent'] != receipt['intent']):
            raise ValueError('Command does not match the receipt intent and index')
        if index == count:
            break  # Dispatched, but its result is unknown.
        acknowledgment = accepted[reference]
        boundary = sequences[index + 1] if index + 1 < len(sequences) else through
        if not (command['sequence'] < acknowledgment['sequence'] < boundary
                and acknowledgment['payload']['env_step'] == start + index + 1):
            raise ValueError('Command confirmation is out of order')
        targets.append(payload['action'])
        proof.update(bytes.fromhex(command['sha256']))
        proof.update(bytes.fromhex(acknowledgment['sha256']))
    return targets, proof.hexdigest()


def _numeric_target(value):
    components = value if isinstance(value, list) else [value]
    return bool(components) and all(type(part) in (int, float) and math.isfinite(part) for part in components)


def _channel_schedules(targets):
    if any(not isinstance(action, dict) for action in targets):
        raise ValueError('A command action is not an object')
    channels = set(targets[0])
    if not channels or any(action.keys() != channels for action in targets):
        raise ValueError('Command channels change within the receipt')
    result = {}
    for name in sorted(channels):
        values = [action[name] for action in targets]
        if not all(_numeric_target(value) for value in values):
            raise ValueError('The command channel has an unsupported target')
        spans, start = [], 1
        for value, group in groupby(values):
            end = start + sum(1 for _ in group)
            spans.append([start, end - 1, value])
            start = end
        result[name] = {'target_runs': len(spans)}
        if len(spans) <= 4:
            result[name]['spans'] = spans
    return result


def summarize_commands(row):
    """Use the source archive when available, including older sealed receipts."""
    try:
        path = Path(row['path']).resolve()
        run = path.parent.parent
        if row['run'] != run.name:
            return None
        reference = {key: row[key] for key in ('id', 'sequence', 'kind', 'path', 'sha256')}
        reference['visibility'] = 'policy'
        source = read_policy_event(run, reference)
        targets, proof = _confirmed_targets(run, source)
        channels = _channel_schedules(targets)
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        # Older snapshots may have a receipt without the original command archive.
        return None
    return model_view({
        'confirmed_controls': len(targets),
        'ends_before_unknown_command': source['payload'].get('unknown_command') is not None,
        'source_chain_sha256': proof,
        'channels': channels,
        'span_columns': ['first_control', 'last_control', 'target'],
        'scope': 'One-based targets of confirmed controls within this receipt. Missing spans have more than four target runs. '
                 'Targets are commands. Measured pose, holding and contact require separate evidence.',
    })
