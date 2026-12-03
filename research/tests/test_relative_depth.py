import unittest
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from snowball.memory import MemoryStore
from snowball.perception import RGB_DA3_RELATIVE_DEPTH, RGB_ONLY, RGB_RELATIVE_DEPTH
from snowball.session import MemorySession
from snowball.trace import RunTrace
from snowball.vision.depth_tool import inspect
from snowball.vision.relative_depth import DepthOrder, _coordinates, _near_to_far
from snowball.vision.relative_depth import episode_model_identity


class RelativeDepthTest(unittest.TestCase):
    def test_read_only_tool_checks_rgb_without_the_simulator_adapter(self):
        from PIL import Image

        with TemporaryDirectory() as temporary, closing(MemoryStore(Path(temporary) / 'memory.sqlite')) as store:
            root = Path(temporary)
            photo = root / 'current.jpg'
            Image.new('RGB', (12, 8), color='blue').save(photo)
            raw = photo.read_bytes()
            digest = sha256(raw).hexdigest()
            estimator = Mock()
            identity = episode_model_identity()
            estimator.order_pixels.return_value = DepthOrder(
                digest, (12, 8), identity['checkpoint'], identity['revision'],
                ((0, 1), (3, 2)), (1, 2),
            )
            session = MemorySession(RunTrace(root / 'replay', {}), store, task='fixture', dependencies={},
                perception_profile=RGB_RELATIVE_DEPTH.name, relative_depth_estimator=estimator)
            observation = session.evidence('observation', {'images': {'head': {'path': str(photo), 'sha256': digest}}})
            args = {'observation_id': observation['id'], 'camera': 'head', 'pixels': [[0, 1], [3, 2]]}
            with patch.dict('sys.modules', {'XPolicyLab': None, 'snowball.rgb_views': None}):
                output = json.loads(inspect(session, args))
                self.assertEqual(output['image_sha256'], digest)
                self.assertEqual(output['executed_actions'], 0)
                self.assertIsNone(session.last_receipt)
                photo.write_bytes(raw + b' ')
                with self.assertRaisesRegex(RuntimeError, 'archive changed'):
                    inspect(session, args)
            estimator.order_pixels.assert_called_once_with(raw, args['pixels'])

    def test_rank_is_invariant_to_positive_affine_scaling_and_allows_ties(self):
        self.assertEqual(_near_to_far([2., 8., 2.]), (2, 1, 2))
        self.assertEqual(_near_to_far([13., 37., 13.]), (2, 1, 2))
        with self.assertRaises(ValueError):
            _near_to_far([float('nan'), 8.])

    def test_validates_pixels_before_inference(self):
        self.assertEqual(_coordinates([[0, 1], [3, 2]], (4, 3)), ((0, 1), (3, 2)))
        for invalid in ([[0, 1], [4, 3]], [[0, 1], [0, 1]], [[0., 1], [2, 1]]):
            with self.assertRaises(ValueError):
                _coordinates(invalid, (4, 3))

    def test_record_never_uses_ordinals_as_metric_or_termination_evidence(self):
        depth = DepthOrder('example', (4, 3), 'checkpoint', 'revision', ((0, 1), (3, 2)), (1, 2))
        record = depth.public_record()
        self.assertEqual(record['metric_geometry'], 'unavailable')
        self.assertEqual(record['approach_termination'], 'unavailable')
        self.assertEqual(record['samples'], [
            {'pixel_uv': [0, 1], 'near_to_far_rank': 1},
            {'pixel_uv': [3, 2], 'near_to_far_rank': 2},
        ])

    def test_profile_pins_model_and_prevents_cross_profile_history(self):
        with TemporaryDirectory() as temporary, closing(MemoryStore(Path(temporary) / 'memory.sqlite')) as store:
            root = Path(temporary)
            trace = RunTrace(root / 'depth', {})
            options = {'task': 'fixture', 'dependencies': {}, 'perception_profile': RGB_RELATIVE_DEPTH.name}
            with self.assertRaisesRegex(ValueError, 'must match'):
                MemorySession(trace, store, **options)
            session = MemorySession(trace, store, **options, relative_depth_estimator=object())
            config = session.evidence('known_config', {})
            session.evidence('observation', {})
            self.assertEqual(store.evidence_payload(config['id'])['relative_depth_model'], episode_model_identity())
            RGB_RELATIVE_DEPTH.check_memory(store)
            with self.assertRaisesRegex(ValueError, 'matching-profile'):
                RGB_ONLY.check_memory(store)
            with self.assertRaisesRegex(ValueError, 'camera/depth'):
                session.evidence('observation', {'depth_snapshots': {'head': 'forbidden'}})
            with self.assertRaisesRegex(ValueError, 'matching RGB profile'):
                RGB_ONLY.check_payload('relative_depth_order', {})

    def test_profile_rejects_history_with_missing_model_pin(self):
        with TemporaryDirectory() as temporary, closing(MemoryStore(Path(temporary) / 'memory.sqlite')) as store:
            root = Path(temporary)
            trace = RunTrace(root / 'old', {})
            payload = {'perception_profile': RGB_RELATIVE_DEPTH.name}
            store.register(trace.event('known_config', payload), payload)
            with self.assertRaisesRegex(ValueError, 'same model revision'):
                RGB_RELATIVE_DEPTH.check_memory(store)

    def test_da3_profile_pins_independent_memory(self):
        with TemporaryDirectory() as temporary, closing(MemoryStore(Path(temporary) / 'memory.sqlite')) as store:
            root = Path(temporary)
            session = MemorySession(RunTrace(root / 'da3', {}), store, task='fixture', dependencies={},
                perception_profile=RGB_DA3_RELATIVE_DEPTH.name, relative_depth_estimator=object())
            config = session.evidence('known_config', {})
            identity = store.evidence_payload(config['id'])['relative_depth_model']
            self.assertEqual(identity['checkpoint'], 'depth-anything/DA3MONO-LARGE')
            self.assertEqual(identity, RGB_DA3_RELATIVE_DEPTH.relative_depth_identity())
            self.assertNotEqual(identity, episode_model_identity())
            RGB_DA3_RELATIVE_DEPTH.check_memory(store)
            with self.assertRaisesRegex(ValueError, 'matching-profile'):
                RGB_RELATIVE_DEPTH.check_memory(store)

            wrong_identity = {'perception_profile': RGB_DA3_RELATIVE_DEPTH.name,
                              'relative_depth_model': episode_model_identity()}
            other = RunTrace(root / 'wrong-checkpoint', {})
            store.register(other.event('known_config', wrong_identity), wrong_identity)
            with self.assertRaisesRegex(ValueError, 'same model revision'):
                RGB_DA3_RELATIVE_DEPTH.check_memory(store)
