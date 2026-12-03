"""A fixed RGB camera learns through the normal public archive and successor."""

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from snowball.memory import MemoryStore
from snowball.perception import RGB_ONLY
from snowball.session import MemorySession
from snowball.snapshots import sha256_file
from snowball.terminal import archive
from snowball.trace import RunTrace
from snowball.vision.screen_direction_tool import inspect, tool
from snowball.vision.screen_motion_recovery import recover_snapshot
from snowball.vision.screen_tracks import observed_image_translation

try:
    import cv2
except ImportError:
    cv2 = None


@unittest.skipIf(cv2 is None, 'OpenCV is required for fixed-camera motion')
class ScreenMotionArchiveTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        rng = np.random.default_rng(723)
        self.background = rng.integers(16, 105, (240, 320), dtype=np.uint8)
        self.patch = rng.integers(126, 254, (70, 77), dtype=np.uint8)

    def session(self, name, store, *, camera_identity='fixed_camera_v1', archive_camera='head',
                profile='rgb_only'):
        return MemorySession(RunTrace(self.root / name, {}), store, task='synthetic',
                             dependencies={'body': 'measured_body', 'cameras': camera_identity},
                             perception_profile=profile, screen_direction_camera=archive_camera)

    def frame(self, session, *, x=0., y=0., position_uv=(0, 0), step=0, after=None, arm='left'):
        frame = self.background.copy()
        u, v = position_uv
        frame[75+v:145+v, 96+u:173+u] = self.patch
        file = session.trace.root / f'frame_{step}.png'
        ok, encoded = cv2.imencode('.png', frame)
        self.assertTrue(ok)
        raw = encoded.tobytes()
        file.write_bytes(raw)
        poses = {name: {'action_pose_world_m_wxyz': [x, y, .2, 1., 0., 0., 0.] if name == arm else
                        [.3, .3, .2, 1., 0., 0., 0.]} for name in ('left', 'right')}
        return session.evidence('observation', {
            'body_measurement_status': 'measured', 'dependencies': session.dependencies,
            'canonical_state': {'coordinate_contract': {'id': 'world_metres',
                                                         'flange_to_action_translation_m': [0., 0., 0.]},
                                'arms': poses},
            'measured_finger_joints_m': {'left': [0., 0.], 'right': [0., 0.]},
            'images': {'head': {'path': str(file), 'sha256': sha256(raw).hexdigest()}},
            'env_step': step, 'capture_timing': {'physics_step_after': 20 + step * 2},
            'after_receipt': after,
        })

    def receipt(self, session, before, start, *, unknown=False):
        return session.evidence('receipt', {
            'before_observation': before['id'], 'execution': 'complete', 'executed_actions': 4,
            'unknown_command': 'unknown' if unknown else None,
            'env_start': start, 'env_end': start + 4,
            'physics_start': 20 + start * 2, 'physics_end': 20 + (start + 4) * 2,
        })

    def previous_episode(self, store, name, *, unknown=False, archive_camera='head', arm='left', x=0.,
                         profile='rgb_only'):
        session = self.session(name, store, archive_camera=archive_camera, profile=profile)
        session.evidence('known_config', {'perception_profile': profile})
        before = self.frame(session, x=x, arm=arm)
        move_x = self.receipt(session, before, 0, unknown=unknown)
        middle = self.frame(session, x=x+.02, position_uv=(12, 0), step=4, after=move_x['id'], arm=arm)
        y = self.receipt(session, middle, 4, unknown=unknown)
        self.frame(session, x=x+.02, y=.02, position_uv=(12, 12), step=8, after=y['id'], arm=arm)
        archive(session, {}, env_steps=8, env_limit=80)
        return [move_x['id'], y['id']]

    def test_current_actor_reads_a_direction_from_three_sealed_rgb_episodes(self):
        snapshot = self.root / 'final_memory.sqlite'
        with closing(MemoryStore(self.root / 'first.sqlite')) as store:
            receipts = [r for i in range(3) for r in self.previous_episode(store, f'episode_{i}')]
            store.freeze(snapshot)
        with closing(MemoryStore.fork_snapshot(snapshot, self.root / 'successor.sqlite')[0]) as store:
            current = self.session('successor', store)
            current.evidence('known_config', {})
            frame = self.frame(current)
            choice = {'observation_id': frame['id'], 'arm': 'left', 'translation_m': [.016, 0., 0.]}
            result = json.loads(inspect(current, choice))
            self.assertEqual((result['status'], result['executed_actions'], result['source_episodes']),
                             ('estimated', 0, 3))
            self.assertEqual(result['source_count'], 6)
            np.testing.assert_allclose(result['direction_uv'], [1., 0.], atol=.15)
            record = store.evidence_payload(result['evidence_id'])
            self.assertCountEqual(record['sources'], receipts)
            self.assertTrue(current.allowed.isdisjoint(receipts))
            self.assertNotIn('intrinsics', json.dumps(record))
            reverse_choice = {'observation_id': frame['id'], 'arm': 'left', 'desired_direction_uv': [0., -1.]}
            reverse = json.loads(inspect(current, reverse_choice))
            self.assertEqual((reverse['status'], reverse['action_frame'], reverse['executed_actions']),
                             ('estimated', 'world_metres', 0))
            np.testing.assert_allclose(reverse['direction_xyz'], [0., -1., 0.], atol=.15)
            self.assertCountEqual(store.evidence_payload(reverse['evidence_id'])['sources'], receipts)
            with self.assertRaises(ValueError):
                inspect(current, {**reverse_choice, 'translation_m': [.02, 0., 0.]})
            self.assertEqual(tool('head')['function']['name'], 'predict_screen_direction')
            with self.assertRaises(ValueError):
                inspect(current, {**choice, 'observation_id': receipts[0]})

            other = self.session('changed_camera', store, camera_identity='different_mount')
            now = self.frame(other)
            result = json.loads(inspect(other, {**choice, 'observation_id': now['id']}))
            self.assertEqual((result['status'], result['source_count']), ('insufficient_history', 0))

    def test_unknown_motion_does_not_become_a_training_example(self):
        with closing(MemoryStore(self.root / 'working.sqlite')) as store:
            self.previous_episode(store, 'episode', unknown=True)
            current = self.session('successor', store)
            frame = self.frame(current)
            result = json.loads(inspect(current, {
                'observation_id': frame['id'], 'arm': 'left', 'translation_m': [.02, 0., 0.],
            }))
            self.assertEqual((result['status'], result['source_count']), ('insufficient_history', 0))

    def test_inverse_can_use_earlier_receipts_in_an_empty_episode(self):
        with closing(MemoryStore(self.root / 'empty.sqlite')) as store:
            session = self.session('current_episode', store)
            frame = self.frame(session)
            directions = [(.02, 0., (12, 0)), (0., 0., (0, 0)), (0., .02, (0, 12)), (0., 0., (0, 0))]
            receipts = []
            for step, (x, y, pixel) in enumerate(directions):
                prior = json.loads(inspect(session, {
                    'observation_id': frame['id'], 'arm': 'left', 'desired_direction_uv': [1., -1.],
                }))
                self.assertEqual(prior['status'], 'insufficient_history')
                result = self.receipt(session, frame, 4*step)
                receipts.append(result['id'])
                frame = self.frame(session, x=x, y=y, position_uv=pixel, step=4*(step + 1), after=result['id'])
            estimate = json.loads(inspect(session, {
                'observation_id': frame['id'], 'arm': 'left', 'desired_direction_uv': [1., -1.],
            }))
            self.assertEqual((estimate['status'], estimate['source_history'], estimate['source_count'],
                              estimate['source_episodes'], estimate['executed_actions']),
                             ('estimated', 'current_episode', 4, 1, 0))
            self.assertEqual(estimate['current_motion_samples'], 4)
            np.testing.assert_allclose(estimate['direction_xyz'], [np.sqrt(.5), -np.sqrt(.5), 0.], atol=.15)
            self.assertCountEqual(store.evidence_payload(estimate['evidence_id'])['sources'], receipts)

            marked = {'observation_id': frame['id'], 'arm': 'left', 'grasp_uv': [135, 108],
                      'desired_direction_uv': [1., -1.]}
            estimate = json.loads(inspect(session, marked))
            self.assertEqual((estimate['status'], estimate['tracking'], estimate['executed_actions']),
                             ('estimated', 'grasp_anchored', 0))
            np.testing.assert_allclose(estimate['direction_xyz'], [np.sqrt(.5), -np.sqrt(.5), 0.], atol=.15)
            evidence = store.evidence_payload(estimate['evidence_id'])
            self.assertEqual(evidence['sources'], receipts)
            self.assertEqual(evidence['grasp_tracks'][-1]['observations'][-1], frame['id'])
            self.assertEqual(evidence['grasp_tracks'][-1]['image_sha256s'][-1], estimate['image_sha256'])
            self.assertEqual(evidence['grasp_tracks'][-1]['grasp_uv_after'], marked['grasp_uv'])

            off_target = json.loads(inspect(session, {**marked, 'grasp_uv': [50, 40]}))
            self.assertEqual((off_target['status'], off_target['source_count']), ('insufficient_history', 0))
            with self.assertRaisesRegex(ValueError, 'exact current full image'):
                inspect(session, {**marked, 'grasp_uv': [320, 108]})

    def test_a_mark_cannot_bridge_an_unconfirmed_receipt(self):
        with closing(MemoryStore(self.root / 'uncertain.sqlite')) as store:
            session = self.session('uncertain_motion', store)
            frame = self.frame(session)
            directions = [(.02, 0., (12, 0)), (0., 0., (0, 0)), (0., .02, (0, 12)), (0., 0., (0, 0))]
            for step, (x, y, pixel) in enumerate(directions):
                receipt = self.receipt(session, frame, 4 * step, unknown=step == 1)
                frame = self.frame(session, x=x, y=y, position_uv=pixel, step=4 * (step + 1), after=receipt['id'])
            result = json.loads(inspect(session, {'observation_id': frame['id'], 'arm': 'left',
                                                  'desired_direction_uv': [1., -1.], 'grasp_uv': [135, 108]}))
            self.assertEqual((result['status'], result['source_count'], result['executed_actions']),
                             ('insufficient_history', 2, 0))

    def test_reverse_tracking_preserves_before_to_after_displacement(self):
        before = self.background.copy()
        after = self.background.copy()
        backward = {'screen_delta': [-5., 3.], 'static_tracks': 140, 'coherent_moving_tracks': 20}
        with patch('snowball.vision.screen_tracks.coherent_image_translation',
                   side_effect=[None, backward]) as track:
            evidence = observed_image_translation(before, after)
        first, second = track.call_args_list
        self.assertIs(first.args[0], before)
        self.assertIs(second.args[0], after)
        self.assertEqual(evidence['screen_delta'], [5., -3.])
        self.assertEqual(evidence['tracking_time_order'], 'reverse')

    def test_recovers_sealed_rgb_and_transfers_to_the_other_arm(self):
        names = [f'legacy_{i}' for i in range(3)]
        source_receipts = []
        with closing(MemoryStore(self.root / 'staging.sqlite')) as store:
            for name in names:
                source_receipts.extend(self.previous_episode(
                    store, name, archive_camera=None, arm='right', x=.22, profile='rgbd_calibrated',
                ))
                run = self.root / name
                (run / 'report.json').write_text('{"status":"PASS","sources_unchanged":true}')
                store.freeze(run / 'final_memory.sqlite')
        source = self.root / names[-1] / 'final_memory.sqlite'
        original_sha = sha256_file(source)
        recovered = self.root / 'recovered.sqlite'
        report = recover_snapshot(source, recovered, runs_dir=self.root, source_runs=names, camera='head')
        self.assertEqual([row['samples'] for row in report['sources']], [2, 2, 2])
        self.assertEqual(report['input_memory_sha256'], original_sha)
        self.assertEqual(sha256_file(source), original_sha)

        with closing(MemoryStore.fork_snapshot(source, self.root / 'original_working.sqlite')[0]) as store:
            with self.assertRaisesRegex(ValueError, 'matching-profile'):
                RGB_ONLY.check_memory(store)
        with closing(MemoryStore.fork_snapshot(recovered, self.root / 'new_working.sqlite')[0]) as store:
            RGB_ONLY.check_memory(store)
            self.assertEqual(store.db.execute('SELECT count(*) FROM evidence').fetchone()[0], 0)
            self.assertEqual(store.revision, 0)
            current = self.session('successor', store)
            frame = self.frame(current)
            result = json.loads(inspect(current, {
                'observation_id': frame['id'], 'arm': 'left', 'desired_direction_uv': [1., -1.],
            }))
            self.assertEqual((result['status'], result['source_arms'], result['source_radius_m'],
                              result['executed_actions']), ('estimated', ['right'], .30, 0))
            np.testing.assert_allclose(result['direction_xyz'], [np.sqrt(.5), -np.sqrt(.5), 0.], atol=.15)
            evidence = store.evidence_payload(result['evidence_id'])
            self.assertCountEqual(evidence['sources'], source_receipts)
