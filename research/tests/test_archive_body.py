"""Verify the body index at the original and projected evidence boundary."""

import json

import pytest

from snowball.body_index import query
from snowball.experience.archive_body import index_projected_body
from snowball.memory import MemoryStore
from snowball.snapshots import sha256_file
from snowball.trace import RunTrace


@pytest.fixture
def archive(tmp_path):
    origin = RunTrace(tmp_path / 'origin', {})
    archived = RunTrace(tmp_path / 'projected', {})
    store = MemoryStore(tmp_path / 'working.sqlite')
    coordinates = {'id': 'source_frame', 'flange_to_action_translation_m': [0., 0., 0.],
                   'orientation_reference_wxyz': [1., 0., 0., 0.]}
    config = {
        'body_hash': 'recorded_body',
        'coordinate_contract': coordinates,
        'planner_setup': {'mounts': {'left_arm': [1, 0, 0]}},
        'execution_protocol': {'control_hz': 25},
    }
    source_config = origin.event('known_config', config)
    ids = {}

    def emit(kind, data, projection=None):
        original = origin.event(kind, data)
        copy = data if projection is None else projection
        projected = archived.event(kind, copy)
        store.register(projected, copy)
        ids[original['id']] = projected['id']
        return original, projected

    def observation(x, receipt=None, measured_x=None):
        return {
            'dependencies': {'body': config['body_hash']},
            'after_receipt': receipt,
            'canonical_state': {
                'coordinate_contract': coordinates,
                'arms': {'left': {'action_pose_world_m_wxyz': [x, 0., 0., 1., 0., 0., 0.],
                                  'action_dimensions': {'left_x': x if measured_x is None else measured_x}}},
            },
        }

    def motion(x, archived_x, *, archived_measured_x=None):
        before, copy_before = emit('observation', observation(0.))
        command, copy_command = emit('command', {'index': 1, 'action': [0.]})
        data = {
            'before_observation': before['id'], 'command_refs': [command['id']],
            'execution': 'complete', 'executed_actions': 1, 'unknown_command': None,
            'env_start': 0, 'env_end': 1, 'physics_start': 0, 'physics_end': 2,
        }
        source, receipt = emit('receipt', {
            **data,
            'plan': {'trace': {'arms': {'left': {
                'target_pose': [x, 0., 0., 1., 0., 0., 0.], 'named': {'left_x': x},
                'private_note_fixture': 'not a projected field',
            }}}},
        }, {**data, 'before_observation': copy_before['id'], 'command_refs': [copy_command['id']]})
        _, copy_after = emit(
            'observation', observation(x, source['id']), observation(archived_x, receipt['id'], archived_measured_x),
        )
        return receipt, copy_after

    def populate():
        return index_projected_body(store, run=archived.root.name, origin=origin.root,
                                    trace_sha256=sha256_file(origin.root / 'events.jsonl'), event_ids=ids)

    yield store, archived, config, source_config, motion, populate
    store.close()


def test_archived_endpoint_preserves_receipt_and_scope(archive):
    store, archived, config, source_config, motion, populate = archive
    receipt, after = motion(.1, .1)
    assert populate() == populate() == 1
    payload, = store.db.execute('SELECT payload FROM body_endpoints').fetchone()
    indexed = json.loads(payload)
    assert indexed['original_sources'][0]['sha256'] == source_config['sha256']
    assert indexed['sources'][-1]['sha256'] == after['sha256']
    assert 'private_note_fixture' not in payload
    assert 'plan' not in store.evidence_payload(receipt['id'])
    parameters = dict(run='receiving', frontier={archived.root.name: archived.sequence},
                      arm='left', target={'x': .1})
    assert query(store, config=config, **parameters)['records'][0]['receipt'] == receipt['id']
    assert query(store, config={**config, 'body_hash': 'other'}, **parameters)['status'] == 'no_match'


def test_bad_projected_measurement_rolls_back_index_rows(archive):
    store, _, _, _, motion, populate = archive
    motion(.1, .1)
    motion(.2, .2, archived_measured_x=.5)
    with pytest.raises(ValueError, match='recorded public measurements'):
        populate()
    assert store.db.execute('SELECT COUNT(*) FROM body_endpoints').fetchone()[0] == 0


def test_transition_uses_the_public_recorded_frame_and_preserves_original_query(archive):
    store, archived, config, _, motion, populate = archive
    receipt, after = motion(.17, .17)
    assert populate() == 1
    access = dict(config=config, run='receiving', frontier={archived.root.name: archived.sequence},
                  arm='left', target={'x': .17})
    ordinary = query(store, **access)
    expanded = query(store, **access, view='action_transition')
    assert query(store, **access, view='endpoint') == ordinary
    assert expanded['matching_observations'] == ordinary['matching_observations']
    assert ordinary['records'][0]['measured']['grasp_world_m_wxyz'][0] == .17
    record, = expanded['records']
    assert 'measured' not in record and record['receipt'] == receipt['id']
    assert record['action_frame_transition'] == {
        'coordinate_contract_id': 'source_frame',
        'orientation_reference_wxyz': [1., 0., 0., 0.],
        'before_observed': {'left_x': 0.},
        'after_observed': {'left_x': .17},
    }
    path = after['path']
    with open(path, 'ab') as stream:
        stream.write(b' ')
    fallback, = query(store, **access, view='action_transition')['records']
    assert fallback['action_frame_transition'] is None
    assert fallback['measured'] == ordinary['records'][0]['measured']
