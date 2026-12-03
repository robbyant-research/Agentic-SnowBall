import copy
from hashlib import sha256
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from snowball.deployment import DATA_ROOT
from snowball.replay import load_prefix, compare_body
from archive_fixtures import staged_fixture

SOURCE=(DATA_ROOT / 'runs/20261018T135626_290364267')


class PrefixTests(unittest.TestCase):
    def test_replay_reads_only_relevant_public_events_through_its_endpoint(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'events').mkdir()
            (root/'manifest.json').write_text(json.dumps({'task': 'fixture', 'layout': 0}))
            (root/'source_hashes.json').write_text('{}')
            observation = {
                'id': 'public-start', 'sequence': 2, 'kind': 'observation', 'visibility': 'policy',
                'payload': {'env_step': 0, 'capture_timing': {'physics_step_after': 0}},
            }
            raw = json.dumps(observation).encode()
            path = root/'events/public-start.json'
            path.write_bytes(raw)
            valid = {key: observation[key] for key in ('id', 'sequence', 'kind', 'visibility')}
            valid.update(path=str(path), sha256=sha256(raw).hexdigest())
            inaccessible = {'path': str(root/'events/unavailable.json'), 'sha256': 'unused'}
            private = {**inaccessible, 'id': 'evaluator', 'sequence': 1, 'kind': 'observation',
                       'visibility': 'evaluation'}
            later = {**inaccessible, 'id': 'future-observation', 'sequence': 3, 'kind': 'observation',
                     'visibility': 'policy'}
            unrelated = {**inaccessible, 'id': 'unrelated', 'sequence': 0, 'kind': 'manager_tool_result',
                         'visibility': 'policy'}
            (root/'events.jsonl').write_text(''.join(
                json.dumps(ref) + '\n' for ref in (unrelated, private, valid, later)
            ))
            prefix = load_prefix(root, 'public-start', task='fixture', layout=0)
            self.assertEqual(prefix['initial'], observation)
            self.assertEqual(prefix['env_actions'], 0)
            self.assertEqual(prefix['chunks'], [])
            with self.assertRaisesRegex(ValueError, 'public observation'):
                load_prefix(root, 'evaluator', task='fixture', layout=0)

    def test_linked_recapture_preserves_the_original_command_prefix(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'events').mkdir()
            (root/'manifest.json').write_text(json.dumps({'task': 'fixture', 'layout': 0}))
            (root/'source_hashes.json').write_text('{}')
            action = {f'{arm}_{part}_joint_state': [0.0] * axes
                      for arm in ('left', 'right') for part, axes in (('arm', 6), ('ee', 1))}
            records = [
                ('start', 'observation', {'env_step': 0, 'capture_timing': {'physics_step_after': 100}}),
                ('command', 'command', {'action': action}),
                ('confirm', 'command_receipt', {'command': 'command', 'env_step': 1,
                                                'physics_start': 100, 'physics_end': 110}),
                ('receipt', 'receipt', {'execution': 'complete', 'before_observation': 'start',
                                        'unknown_command': None, 'command_refs': ['command'],
                                        'accepted_actions': 1, 'executed_actions': 1, 'planned_actions': 1,
                                        'physics_start': 100, 'physics_end': 110, 'env_start': 0, 'env_end': 1}),
                ('initial_capture', 'observation', {'after_receipt': 'receipt', 'env_step': 1,
                                                     'capture_timing': {'physics_step_after': 110}}),
                ('recapture', 'observation', {'after_receipt': 'receipt', 'env_step': 1,
                                              'capture_timing': {'physics_step_after': 110}}),
            ]

            def write_records():
                index = []
                for sequence, (identity, kind, payload) in enumerate(records):
                    ref = {'id': identity, 'kind': kind, 'sequence': sequence, 'visibility': 'policy'}
                    filename = root / 'events' / f'{identity}.json'
                    raw = json.dumps({**ref, 'payload': payload}).encode()
                    filename.write_bytes(raw)
                    index.append(json.dumps({**ref, 'path': str(filename), 'sha256': sha256(raw).hexdigest()}))
                (root/'events.jsonl').write_text('\n'.join(index) + '\n')

            write_records()
            prefix = load_prefix(root, 'recapture', task='fixture', layout=0)
            self.assertEqual(prefix['env_actions'], 1)
            self.assertEqual(prefix['chunks'][0]['post']['id'], 'recapture')
            self.assertEqual(prefix['chunks'][0]['actions'], [action])

            records[-1][2]['capture_timing']['physics_step_after'] = 111
            write_records()
            with self.assertRaisesRegex(ValueError, 'same physics step'):
                load_prefix(root, 'recapture', task='fixture', layout=0)

    def test_real_prefix_is_complete_scene_commands_not_robot_teleport(self):
        staged_fixture(SOURCE/'manifest.json')
        prefix=load_prefix(SOURCE,SOURCE.name+':e001030',task='insert_key',layout=0)
        self.assertEqual(prefix['env_actions'],272)
        self.assertEqual(len(prefix['chunks']),24)
        self.assertEqual(sum(len(c['actions']) for c in prefix['chunks']),272)
        self.assertEqual(prefix['chunks'][-1]['post']['id'],SOURCE.name+':e001030')
        self.assertEqual(prefix['chunks'][-1]['actions'][-1]['left_ee_joint_state'],[0.])
        with self.assertRaises(ValueError):
            load_prefix(SOURCE,SOURCE.name+':e001030',task='insert_key',layout=1)
        actual=prefix['chunks'][-1]['post']['payload']
        self.assertEqual(compare_body(actual,actual)['status'],'PASS')
        divergent=copy.deepcopy(actual);divergent['measured_finger_joints_m']['left'][0]=0
        self.assertEqual(compare_body(actual,divergent)['status'],'NEEDS_WORK')
