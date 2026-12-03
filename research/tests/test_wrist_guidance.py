import hashlib
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from archive_fixtures import require_robodojo

require_robodojo()

from snowball import path_overlay, wrist_guidance
from snowball.memory import MemoryStore
from snowball.perception import RGB_ONLY
from snowball.session import MemorySession
from snowball.trace import RunTrace


class GeometryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = MemoryStore(self.root / 'memory.sqlite')
        self.addCleanup(self.store.close)
        self.session = MemorySession(RunTrace(self.root / 'run', {}), self.store,
                                     task='fixture', dependencies={'body': 'fixture'})
        image = self.root / 'wrist.jpg'
        Image.new('RGB', (160, 120)).save(image)
        self.rgb = {'path': str(image), 'sha256': hashlib.sha256(image.read_bytes()).hexdigest()}
        self.camera = 'cam_left_wrist'
        self.k = np.array([[100, 0, 80], [0, 100, 60], [0, 0, 1]])
        self.v = np.array([[0, 1, 0, .1], [-1, 0, 0, -.2], [0, 0, 1, .3], [0, 0, 0, 1]])
        self.data = {'images': {self.camera: self.rgb},
                     'body_visual_reference': {'views': {self.camera: {
                        'image_sha256': self.rgb['sha256'], 'resolution_wh': [160, 120],
                        'intrinsics_K': self.k.tolist(), 'world_to_optical_ros': self.v.tolist()}}},
                     'canonical_state': {'coordinate_contract': {'id': 'frame',
                                                                 'flange_to_action_translation_m': [.1, 0, 0]},
                        'arms': {'left': {'action_pose_world_m_wxyz': [-.2, -.1, .2, 1, 0, 0, 0]}}}}

    def capture(self, data=None):
        ref = self.session.evidence('observation', self.data if data is None else data)
        return {'camera': self.camera, 'arm': 'left', 'observation_id': ref['id'],
                'target_uv': [100, 50]}

    def set_depth(self, depth):
        file = self.root / 'depth.npy'
        np.save(file, depth)
        self.data['depth_snapshots'] = {self.camera: {
            'path': str(file), 'sha256': hashlib.sha256(file.read_bytes()).hexdigest(),
            'encoding': 'float32_optical_Z_metres', 'aligned_RGB_sha256': self.rgb['sha256']}}

    def test_metric_rotated_camera_and_missing_depth(self):
        self.set_depth(np.full((120, 160), .8, dtype=np.float32))
        data = wrist_guidance.measure(self.session, self.capture())
        self.assertEqual(data['status'], 'metric_surface_offset')
        np.testing.assert_allclose(data['delta_world_m'], [.08, .16, .3], atol=1e-6)
        self.assertIsNone(data['orientation_delta_deg'])
        self.data.pop('depth_snapshots')
        data = wrist_guidance.measure(self.session, self.capture())
        self.assertEqual(data['status'], 'bearing_only')
        self.assertNotIn('delta_world_m', data)
        self.assertAlmostEqual(np.dot(data['perpendicular_grasp_to_ray_world_m'],
                                      data['ray_direction_world']), 0., places=5)
        self.assertEqual(data['grasp_pixel_source'], 'calibrated_measured_grasp')

    def test_measurement_is_registered_and_linked_to_its_actual_source(self):
        from snowball.episode_index import build, directory
        from manager_fixtures import PreparationClient

        pins = {'body': 'fixture', 'cameras': 'calibration', 'depth': 'optical-z'}
        self.session.dependencies.update(pins)
        self.data['dependencies'] = pins
        self.data['canonical_state']['arms']['left']['action_dimensions'] = {'left_x': -.2}
        self.set_depth(np.full((120, 160), .8, dtype=np.float32))
        args = self.capture()
        self.session.evidence('policy_decision', {'tool': 'measure_grasp_offset', 'observation_id': args['observation_id']})
        result = json.loads(wrist_guidance.inspect(self.session, args))
        source = result['evidence_id']
        self.assertEqual(self.session._automatic_observations['grasp_offset_measurement'], source)
        data = self.store.evidence_payload(source)
        self.assertEqual((data['dependencies'], data['observation_id'], data['executed_actions']),
                         (pins, args['observation_id'], 0))
        end = self.session.source_frontier()[self.session.episode]
        navigation = directory(self.store, self.session.episode, 0, end, 'measurements')['entries']
        self.assertEqual(navigation[0]['id'], source)
        self.assertNotIn('delta_world_m', navigation[0])
        self.assertEqual(build(self.session.trace.root)['windows'][0]['measurement_sequences'],
                         [navigation[0]['sequence']])
        self.session.attach_manager(PreparationClient())
        manager = self.session.manager
        manager.run('Prepare the offline fixture', 'prepare')
        manager.purpose = 'learn'
        packet, _ = manager._evidence({'measurements': [source]})
        self.assertEqual(set(packet['delivered_sources']), {args['observation_id'], source})
        self.assertEqual(packet['records'][1]['data']['delta_world_m'], result['delta_world_m'])

    def test_mixed_depth_and_wrong_provenance(self):
        d = np.full((120, 160), .8, dtype=np.float32)
        d[50, 99] = .4
        self.set_depth(d)
        data = wrist_guidance.measure(self.session, self.capture())
        self.assertEqual(data['depth_status'], 'mixed_or_uncertain_depth_patch')
        self.data['depth_snapshots'][self.camera]['aligned_RGB_sha256'] = 'wrong'
        with self.assertRaises(RuntimeError):
            wrist_guidance.measure(self.session, self.capture())

    def test_nearby_edge_is_reported_outside_valid_center_patch(self):
        depth = np.full((120, 160), .8, dtype=np.float32)
        depth[50, 104:] = .4
        self.set_depth(depth)
        result = wrist_guidance.measure(self.session, self.capture())
        self.assertEqual(result['status'], 'metric_surface_offset')
        self.assertTrue(result['depth_discontinuity_within_5px'])

    def test_rgb_only_excludes_calibration_and_rejects_stale(self):
        self.session.perception = SimpleNamespace(calibrated_camera=False, depth=False, check_payload=lambda *_: None)
        stale = self.capture()
        current = self.capture()
        with self.assertRaises(ValueError):
            wrist_guidance.measure(self.session, stale)
        result = wrist_guidance.measure(self.session, {**current, 'grasp_uv': [80, 60]})
        self.assertEqual(result['status'], 'pixel_offset_only')
        self.assertEqual(result['target_minus_grasp_uv'], [20, -10])
        self.assertFalse({'delta_world_m', 'ray_direction_world'} & result.keys())

    def test_partial_camera_metadata_stays_in_optical_frame(self):
        self.set_depth(np.full((120, 160), .8, dtype=np.float32))
        view = self.data['body_visual_reference']['views'][self.camera]
        del view['world_to_optical_ros']
        result = wrist_guidance.measure(self.session, self.capture())
        self.assertEqual(result['status'], 'optical_surface_only')
        np.testing.assert_allclose(result['target_optical_xyz_m'], [.16, -.08, .8])
        self.assertNotIn('delta_world_m', result)
        del view['intrinsics_K']
        result = wrist_guidance.measure(self.session, self.capture())
        self.assertEqual(result['status'], 'optical_depth_only')
        self.assertAlmostEqual(result['optical_z_m'], .8)

    def test_same_bearing_at_distinct_depths(self):
        deltas = []
        for z in (.4, .8):
            self.set_depth(np.full((120, 160), z, dtype=np.float32))
            args = self.capture()
            result = wrist_guidance.measure(self.session, args)
            deltas.append(result['delta_world_m'])
        self.assertGreater(np.linalg.norm(np.subtract(*deltas)), .4)
        self.session.perception = SimpleNamespace(calibrated_camera=True, depth=False)
        result = wrist_guidance.measure(self.session, args)
        ray = np.asarray(result['ray_direction_world'])
        for delta in deltas:
            projected = delta - (delta @ ray) * ray
            np.testing.assert_allclose(projected, result['perpendicular_grasp_to_ray_world_m'], atol=2e-6)
        self.assertEqual(result['axial_relation'], 'unknown')
        self.assertNotIn('optical_z_m', result)

    def test_rgb_history_uses_actual_consecutive_receipt_chain(self):
        self.session.perception = RGB_ONLY
        self.data.pop('body_visual_reference')
        self.session.evidence('known_config', {})
        offsets = [[.02, 0, 0], [-.018, .001, 0], [0, .02, 0],
                   [0, -.015, 0], [.015, .012, 0], [-.012, -.008, 0], [0, 0, 0]]
        jacobian = np.array([[-800, 350, 0], [380, 820, 0]])
        earlier = []
        for i, position in enumerate(offsets):
            data = copy.deepcopy(self.data)
            data['control_elapsed_s'] = i * .4
            data['dependencies'] = {'body': 'fixture', 'cameras': 'wrist-rgb'}
            data['measured_finger_joints_m'] = {'left': [.015, .015]}
            data['canonical_state']['arms']['left']['action_pose_world_m_wxyz'][:3] = position
            if i:
                receipt = self.session.evidence('receipt', {
                    'before_observation': args['observation_id'], 'executed_actions': 1,
                    'execution': 'complete', 'tracking': {'status': 'tracked'}})
                data['after_receipt'] = receipt['id']
            args = self.capture(data)
            args['target_uv'] = np.rint([90, 65] + jacobian @ position).astype(int).tolist()
            if i < len(offsets) - 1:
                earlier.append({k: args[k] for k in ('observation_id', 'target_uv')})
        result = json.loads(wrist_guidance.inspect(self.session, {**args, 'grasp_uv': [80, 60], 'earlier': earlier}))
        self.assertEqual(result['status'], 'local_image_translation_estimate')
        self.assertEqual(len(result['probe_sources']), 7)
        self.assertNotIn('optical_z_m', result)
        stored = self.store.evidence_payload(result['evidence_id'])
        self.assertEqual(stored['delta_world_m'], result['delta_world_m'])
        RGB_ONLY.check_memory(self.store)
        from snowball.episode_index import directory
        page = directory(self.store, self.session.episode, 0, self.session.source_frontier()[self.session.episode],
                         'measurements', perception=RGB_ONLY)
        self.assertEqual(page['entries'][0]['id'], result['evidence_id'])
        self.assertNotIn('delta_world_m', page['entries'][0])
        for invalid in ({**stored, 'target_world_xyz_m': [.1, .2, .3]},
                        {**stored, 'status': 'pixel_offset_only'},
                        {**stored, 'probe_sources': []}):
            with self.assertRaises(ValueError):
                self.session.evidence('grasp_offset_measurement', invalid)
        rejected = wrist_guidance.measure(self.session, {**args, 'grasp_uv': [80, 60], 'earlier': earlier[::-1]})
        self.assertEqual(rejected['local_estimate_status'], 'unavailable')
        self.assertNotIn('delta_world_m', rejected)

    def test_dynamic_fit_is_bounded_and_observes_sign(self):
        positions = np.asarray([[.02, 0, 0], [-.018, .001, 0], [0, .020, 0], [0, -.015, 0], [.015, .012, 0], [-.012, -.008, 0], [0, 0, 0]])
        j = np.array([[-800, 350, 0], [380, 820, 0]])
        target = np.asarray([90., 65.])
        pixels = positions @ j.T + target
        output = wrist_guidance.fit_local_translation(positions, pixels, [80., 60.])
        delta = output['delta_world_m']
        self.assertLessEqual(np.linalg.norm(delta), .010001)
        self.assertLess(np.linalg.norm(target + j @ delta - [80., 60.]), np.linalg.norm(target - [80., 60.]))
        bad = pixels.copy()
        bad[0] += [17., 26.]
        with self.assertRaises(ValueError):
            wrist_guidance.fit_local_translation(positions, bad, [80., 60.])
        with self.assertRaises(ValueError):
            wrist_guidance.fit_local_translation(np.zeros((7, 3)), pixels, [80., 60.])

    def test_overlay_clips_path_and_records_identity_without_motion(self):
        paths = [{'left': np.array([[-.2, -.1, .2], [-.1, -.1, .2],
                                   [-.1, 1., .2], [-.15, 1., .2], [-.15, -.1, .2]])}]
        args = self.capture()
        record = {'id': 'p', 'source_observation': args['observation_id'],
                  'committed_count': 1, 'command_hashes': ['x'], 'stages': [{'observe_after': True}]}
        status, parts = path_overlay.preview(self.session, record, self.camera, paths)
        self.assertEqual(status['status'], 'rendered')
        self.assertEqual(status['stages'][0]['visible_segments'], 3)
        self.assertTrue(status['stages'][0]['observe_after'])
        ref = json.loads(parts[0]['text'].removeprefix('RGB_REFERENCE '))
        self.assertEqual(ref['temporal_role'], 'robot_plan_preview')
        self.assertEqual(ref['source_RGB_sha256'], self.rgb['sha256'])
        self.assertEqual(ref['source_image_origin_in_panel_uv'], [0, 0])
        overlay_path = next(self.session.trace.root.glob('derived/plan_preview_*.jpg'))
        with Image.open(overlay_path) as image:
            self.assertEqual(image.size, (160, 120))
        self.assertEqual(self.session.current_observation['id'], args['observation_id'])
        self.assertIsNone(self.session.last_receipt)
        self.assertIsNone(path_overlay.visible_segment([0, 0, -1], [0, 0, -2], self.k, 160, 120))
        p = path_overlay.visible_segment([0, 0, -.3], [.1, 0, .3], self.k, 160, 120)
        self.assertIsNotNone(p)
        self.assertGreaterEqual(p[0][0], 80)


if __name__ == '__main__':
    unittest.main()
