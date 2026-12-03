"""Derive body endpoints from an attested public trace and its projected archive."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from ..body_index import index_observation
from .source_archive import public_record


@dataclass(frozen=True)
class _ArchivedBody:
    """Inputs from the original public events for one projected body observation."""

    configuration: dict
    arms: dict
    original_sources: list[dict]


def _source_event(run, reference):
    expected = run / 'events' / (reference['id'].split(':')[-1] + '.json')
    path = Path(reference['path'])
    if (reference['id'] != f'{run.name}:{expected.stem}' or path.resolve() != expected
            or expected.parent != run / 'events'):
        raise ValueError('Original event path is outside its run')
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != reference['sha256']:
        raise ValueError('Original event differs from its pinned bytes')
    event = json.loads(raw)
    if any(event[key] != reference[key] for key in ('id', 'kind', 'sequence', 'visibility')):
        raise ValueError('Original event identity differs')
    return event['payload']


def _same_body(physical, projected, configuration):
    body = physical.get('canonical_state')
    recorded = projected.get('canonical_state')
    if recorded is None or body is None:
        return False
    return (
        recorded['coordinate_contract'] == body['coordinate_contract'] == configuration['coordinate_contract']
        and projected['dependencies']['body'] == physical['dependencies']['body'] == configuration['body_hash']
        and recorded['arms'].keys() == body['arms'].keys()
        and all(
            arm['action_pose_world_m_wxyz'] == body['arms'][name]['action_pose_world_m_wxyz']
            and arm.get('finger_displacements_m') == body['arms'][name].get('finger_displacements_m')
            and arm.get('action_dimensions') == body['arms'][name].get('action_dimensions')
            for name, arm in recorded['arms'].items()
        )
    )


def _arm_projection(arms):
    def finite(value):
        return type(value) in (int, float) and isfinite(value)

    result = {}
    for name, arm in arms.items():
        if name not in ('left', 'right'):
            raise ValueError('Unknown arm in the public receipt')
        named, target = arm.get('named'), arm.get('target_pose')
        if (named is not None and (not isinstance(named, dict) or not all(map(finite, named.values())))
                or target is not None and (not isinstance(target, list) or len(target) != 7
                                           or not all(map(finite, target)) or not any(target[3:]))):
            raise ValueError('The public receipt has invalid measured-frame action parameters')
        result[name] = {key: arm[key] for key in ('named', 'target_pose') if key in arm}
    return result


def index_projected_body(store, *, run: str, origin: Path, trace_sha256: str,
                         event_ids: Mapping[str, str]) -> int:
    """Index a projected run using its exact original-to-archive event IDs.

    The caller supplies a pinned public event ledger and the ID map from archival
    ingestion. Only the original body configuration and receipt arm metadata
    contribute to the derived index. The registered archive evidence is read-only.
    The return value counts verified endpoint rows, including identical reimports.
    """
    origin = origin.resolve()
    ledger = (origin / 'events.jsonl').read_bytes()
    if sha256(ledger).hexdigest() != trace_sha256:
        raise ValueError('Original public ledger hash mismatch')
    original_ids = {projected: original for original, projected in event_ids.items()}
    if (len(original_ids) != len(event_ids)
            or any(not k.startswith(run + ':e') or not v.startswith(origin.name + ':e')
                   for k, v in original_ids.items())):
        raise ValueError('Expected a one-to-one mapping between the source and archive runs')
    originals = {}
    for line in ledger.splitlines():
        ref = json.loads(line)
        if ref['visibility'] == 'policy' and ref['kind'] in ('known_config', 'observation', 'receipt'):
            originals[ref['id']] = ref
    (config_ref,) = (ref for ref in originals.values() if ref['kind'] == 'known_config')
    config = _source_event(origin, config_ref)

    @cache
    def verified_pair(archived_id, kind):
        original = originals.get(original_ids.get(archived_id))
        if original is None or original['kind'] != kind:
            raise ValueError('The projected event has no corresponding public original')
        row = store.db.execute('SELECT sha256 FROM evidence WHERE id=?', (archived_id,)).fetchone()
        if row is None:
            raise ValueError('The projected event is missing from the archive')
        projected = public_record(store, {'id': archived_id, 'sha256': row['sha256']}, kind, run)
        return projected, _source_event(origin, original), original

    with store.db:
        count = 0
        observations = store.db.execute(
            "SELECT id FROM evidence WHERE run=? AND kind='observation' "
            "AND json_extract(payload,'$.after_receipt') IS NOT NULL ORDER BY sequence", (run,),
        ).fetchall()
        for row in observations:
            after_id = row['id']
            after, source_after, after_ref = verified_pair(after_id, 'observation')
            receipt_id = after['after_receipt']
            receipt, source_receipt, receipt_ref = verified_pair(receipt_id, 'receipt')
            before_id = receipt['before_observation']
            before, source_before, before_ref = verified_pair(before_id, 'observation')
            if (source_after['after_receipt'] != receipt_ref['id']
                    or source_receipt['before_observation'] != before_ref['id']
                    or not before_ref['sequence'] < receipt_ref['sequence'] < after_ref['sequence']):
                raise ValueError('The archived body interval has different original endpoints')
            if (source_receipt['execution'] not in ('complete', 'partial')
                    or source_receipt['executed_actions'] <= 0 or source_receipt.get('unknown_command')):
                continue
            if (any(receipt[key] != source_receipt[key] for key in
                    ('execution', 'executed_actions', 'env_start', 'env_end', 'physics_start', 'physics_end'))
                    or receipt.get('unknown_command') or receipt.get('policy_stop')
                    or receipt['command_refs'] != [event_ids.get(cmd) for cmd in source_receipt['command_refs']]
                    or len(receipt['command_refs']) != receipt['executed_actions']):
                raise ValueError('The projected receipt differs from its executed public commands')
            if not _same_body(source_before, before, config) or not _same_body(source_after, after, config):
                raise ValueError('The projected body differs from its recorded public measurements')
            arms = source_receipt.get('plan', {}).get('trace', {}).get('arms', {})
            projection = _arm_projection(arms)
            hash_refs = [{key: ref[key] for key in ('id', 'sha256')}
                         for ref in (config_ref, before_ref, receipt_ref, after_ref)]
            count += index_observation(store, after_id, archived_body=_ArchivedBody(config, projection, hash_refs))
    return count
