import base64,hashlib,json,tempfile,unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
from unittest.mock import Mock, patch
import test_policy_pipeline as f
from snowball import rgb_views
from snowball.codex_cli import CodexCliClient,CodexCliFailure
from snowball.policy import EefAgentPolicy
from snowball.memory import MemoryStore
from snowball.perception import RGB_RELATIVE_DEPTH
from snowball.session import MemorySession
from snowball.trace import RunTrace, plain
from snowball.information import source_view
from snowball.vision import depth_tool
from snowball.vision.relative_depth import DEFAULT_CHECKPOINT, DEFAULT_REVISION, DepthOrder
from XPolicyLab.utils.process_data import encode_image_bit,decode_image_bit


class RGBViews(unittest.TestCase):
    setUp=f.PolicyPipelineTests.setUp
    tearDown=f.PolicyPipelineTests.tearDown

    def source(self,color=(250,10,20)):
        image=np.zeros((64,96,3),np.uint8);image[:]=color;raw=encode_image_bit(image,quality=95)
        path=Path(self.temp.name)/('source'+str(self.trace.sequence)+'.jpg');path.write_bytes(raw)
        ref=self.session.evidence('observation',{'state':plain(self.observation.state),'dependencies':self.deps,
            'images':{'head':{'path':str(path),'sha256':hashlib.sha256(raw).hexdigest()}}})
        self.observation=replace(self.observation,images={'head':image},extra={'evidence_id':ref['id']})
        return ref

    def client(self):
        c=object.__new__(CodexCliClient);c._submitted=0;c._messages_ref=None;c.role='policy';c.session_id=None
        c.workspace=Path(self.temp.name)/'transport';(c.workspace/'images').mkdir(parents=True)
        return c

    def test_relative_depth_tool_uses_only_current_archived_rgb(self):
        root = Path(self.temp.name)
        self.trace = RunTrace(root / 'depth', {})
        store = MemoryStore(root / 'depth.sqlite')
        self.addCleanup(store.close)
        estimator = Mock()
        self.session = MemorySession(
            self.trace, store, task='fixture', dependencies=self.deps,
            perception_profile=RGB_RELATIVE_DEPTH.name, relative_depth_estimator=estimator,
        )
        self.session.evidence('known_config', {})
        ref = self.source()
        source = self.session.current_observation['data']['images']['head']
        pixels = [[20, 20], [30, 25]]
        estimator.order_pixels.return_value = DepthOrder(
            source['sha256'], (96, 64), DEFAULT_CHECKPOINT, DEFAULT_REVISION, ((20, 20), (30, 25)), (2, 1),
        )
        policy = EefAgentPolicy(action_spec=self.spec, env={'L4_INSPECT_DEPTH': 'off'}, client=f.Client([]),
                                planner=lambda **_: None, research=self.session)
        names = {entry['function']['name'] for entry in policy._build_tools(self.spec)}
        self.assertIn(depth_tool.NAME, names)
        self.assertTrue(self.session.perception.forbidden_tools.isdisjoint(names))
        arguments = {'observation_id': ref['id'], 'camera': 'head', 'pixels': pixels}
        outcome = policy._handle_motion(depth_tool.NAME, arguments, self.observation)
        self.assertIsNone(outcome.chunk)
        self.assertIsNone(self.session.last_receipt)
        result = json.loads(outcome.tool_result)
        self.assertEqual(result['image_sha256'], source['sha256'])
        self.assertEqual(result['metric_geometry'], 'unavailable')
        self.assertEqual(result['approach_termination'], 'unavailable')
        self.assertEqual(result['executed_actions'], 0)
        self.assertEqual(store.evidence_payload(result['evidence_id'])['observation_id'], ref['id'])
        with self.assertRaises(ValueError):
            source_view('relative_depth_order', result)
        estimator.order_pixels.assert_called_once_with(Path(source['path']).read_bytes(), pixels)
        self.source()
        with self.assertRaisesRegex(ValueError, 'exact current'):
            depth_tool.inspect(self.session, arguments)
        estimator.order_pixels.assert_called_once()

    def test_default_profile_omits_depth_comparison_tool(self):
        ref = self.source()
        policy = EefAgentPolicy(action_spec=self.spec, env={}, client=f.Client([]),
                                planner=lambda **_: None, research=self.session)
        names = {entry['function']['name'] for entry in policy._build_tools(self.spec)}
        self.assertNotIn(depth_tool.NAME, names)
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            depth_tool.inspect(self.session, {'observation_id': ref['id'], 'camera': 'head', 'pixels': [[1, 2], [3, 4]]})

    def test_registered_crop_rgb_identity_and_transport(self):
        ref=self.source();parts=rgb_views.inspect(self.session,{'observation_id':ref['id'],'camera':'head','roi':[10,10,50,40]})
        result=json.loads(parts[0]['text']);self.assertEqual(result['views'][0]['view_kind'],'crop')
        raw=base64.b64decode(parts[2]['image_url']['url'].split(',')[1]);image=decode_image_bit(raw)
        self.assertEqual(image.shape,(30,40,3));self.assertGreater(int(image[0,0,0]),230);self.assertLess(int(image[0,0,2]),40)
        directory=Path(self.temp.name)/'packet';directory.mkdir()
        history,images=self.client()._input([{'role':'tool','content':parts}],directory)
        self.assertEqual(len(images),2);self.assertEqual(history[0]['content'][2]['temporal_role'],'local_rgb_evidence')
        with self.assertRaises(ValueError):source_view('rgb_inspection',result)  # derived read is not raw physical authority

    def test_pair_tracking_stays_shadow_and_marked_points_are_arithmetic(self):
        before=self.source();post=self.source((240,20,30))
        parts=rgb_views.inspect(self.session,{'observation_id':post['id'],'camera':'head','compare_to':before['id'],
            'roi':[10,10,50,40],'points':{'jaw':[20,20],'target':[30,25]}})
        data=json.loads(parts[0]['text']);self.assertEqual(len(data['views']),4)
        self.assertNotIn('texture_motion',data['estimates'])
        self.assertEqual(data['estimates']['marked_pixel_relationships']['relations'][0]['second_minus_first_px'],[10,5])
        self.assertTrue(any(json.loads(l)['kind']=='rgb_tracking_shadow' for l in (self.trace.root/'events.jsonl').read_text().splitlines()))
        self.assertNotIn('displacement_px',json.dumps(parts))

    def test_changed_archive_bounds_stale_sources_and_unknown_cameras_rejected(self):
        old=self.source();new=self.source()
        for args in ({'observation_id':old['id'],'camera':'head'},
                     {'observation_id':new['id'],'camera':'missing'},
                     {'observation_id':new['id'],'camera':'head','roi':[-1,0,4,4]},
                     {'observation_id':new['id'],'camera':'head','compare_to':new['id']}):
            with self.assertRaises(ValueError):rgb_views.inspect(self.session,args)
        Path(new['path']).exists()  # source event is independent of image file
        image=self.session.current_observation['data']['images']['head'];Path(image['path']).write_bytes(b'changed')
        with self.assertRaises(RuntimeError):rgb_views.inspect(self.session,{'observation_id':new['id'],'camera':'head'})

    def test_selected_natural_feedback_replaces_full_and_partial_restores_full(self):
        self.source();p=EefAgentPolicy(action_spec=self.spec,env={},client=f.Client([]),planner=lambda **_:None,research=self.session)
        p._next_feedback={'cameras':['head'],'rois':{'head':[10,10,50,40]}}
        msg=p._observation_message(self.observation)
        refs=[json.loads(x['text'].removeprefix('RGB_REFERENCE ')) for x in msg['content'] if x.get('text','').startswith('RGB_REFERENCE ')]
        self.assertEqual([r['view_kind'] for r in refs],['crop','thumbnail'])
        self.assertTrue(all(r['temporal_role']=='new_observation' for r in refs))
        self.session.evidence('receipt',{'execution':'partial'})
        p._next_feedback={'cameras':['head'],'rois':{'head':[10,10,50,40]}}
        msg=p._observation_message(self.observation)
        self.assertEqual(sum(x['type']=='image_url' for x in msg['content']),1)
        self.assertIn('all full RGB',msg['content'][0]['text'])

    def test_camera_selection_without_rois_delivers_full_selected_view(self):
        self.source()
        policy = EefAgentPolicy(action_spec=self.spec, env={}, client=f.Client([]),
                                planner=lambda **_: None, research=self.session)
        policy._next_feedback = {'cameras': ['head']}
        message = policy._observation_message(self.observation)
        refs = [json.loads(part['text'].removeprefix('RGB_REFERENCE '))
                for part in message['content']
                if part.get('text', '').startswith('RGB_REFERENCE ')]
        self.assertEqual([(ref['camera'], ref['view_kind']) for ref in refs], [('head', 'full')])
        self.assertIn('Selected feedback cameras=', message['content'][0]['text'])
        self.assertEqual(policy.calls, 0)

    def test_complete_coverage_tracking_fault_always_delivers_full_RGB(self):
        self.source();p=EefAgentPolicy(action_spec=self.spec,env={},client=f.Client([]),planner=lambda **_:None,research=self.session)
        for status in ('interrupted','unreached','unknown'):
            self.session.evidence('receipt',{'execution':'complete','selected_command_coverage':'complete','tracking':{'status':status}})
            p._next_feedback={'cameras':['head'],'rois':{'head':[10,10,50,40]}}
            msg=p._observation_message(self.observation)
            refs=[json.loads(x['text'].removeprefix('RGB_REFERENCE ')) for x in msg['content'] if x.get('text','').startswith('RGB_REFERENCE ')]
            self.assertEqual([r.get('view_kind') for r in refs],['full'])
            self.assertIn('all full RGB',msg['content'][0]['text'])

    def test_explicit_invalid_tracking_shape_preserves_full_RGB_fallback(self):
        self.source();p=EefAgentPolicy(action_spec=self.spec,env={},client=f.Client([]),planner=lambda **_:None,research=self.session)
        for tracking in (None,'unknown',[]):
            self.session.evidence('receipt',{'execution':'complete','tracking':tracking})
            p._next_feedback={'cameras':['head'],'rois':{'head':[10,10,50,40]}}
            msg=p._observation_message(self.observation)
            self.assertIn('all full RGB',msg['content'][0]['text'])
            self.assertEqual(sum(x['type']=='image_url' for x in msg['content']),1)

    def test_transport_rejects_missing_derived_source_identity(self):
        ref=self.source();parts=rgb_views.inspect(self.session,{'observation_id':ref['id'],'camera':'head','roi':[10,10,50,40]})
        source=json.loads(parts[1]['text'].removeprefix('RGB_REFERENCE '));source.pop('source_RGB_sha256')
        parts[1]['text']='RGB_REFERENCE '+json.dumps(source)
        directory=Path(self.temp.name)/'bad_packet';directory.mkdir()
        with self.assertRaises(CodexCliFailure):self.client()._input([{'role':'tool','content':parts}],directory)
        self.assertFalse(list((Path(self.temp.name)/'transport/images').iterdir()))

    def test_optional_thumbnail_failure_returns_full_current_RGB_without_motion_retry(self):
        import cv2
        self.source();p=EefAgentPolicy(action_spec=self.spec,env={},client=f.Client([]),planner=lambda **_:None,research=self.session)
        before=self.session.last_receipt['id'];p._next_feedback={'cameras':['head'],'rois':{'head':[10,10,50,40]}}
        with patch.object(cv2,'resize',side_effect=cv2.error('synthetic optional transform error')):
            msg=p._observation_message(self.observation)
        self.assertEqual(sum(x['type']=='image_url' for x in msg['content']),1)
        self.assertEqual(self.session.last_receipt['id'],before)
        self.assertIn('all full RGB',msg['content'][0]['text']);self.assertEqual(p.calls,0)

    def test_source_integrity_failure_is_never_swallowed_as_optional_fallback(self):
        self.source();p=EefAgentPolicy(action_spec=self.spec,env={},client=f.Client([]),planner=lambda **_:None,research=self.session)
        image=self.session.current_observation['data']['images']['head'];Path(image['path']).write_bytes(b'changed')
        p._next_feedback={'cameras':['head'],'rois':{'head':[10,10,50,40]}}
        with self.assertRaisesRegex(RuntimeError,'archive changed'):p._observation_message(self.observation)

    def test_production_inspection_and_natural_feedback_fail_hard_on_source_faults(self):
        for fault in ('sha','decode'):
            ref=self.source();p=EefAgentPolicy(action_spec=self.spec,env={},client=f.Client([]),planner=lambda **_:None,research=self.session)
            image=self.session.current_observation['data']['images']['head']
            if fault=='sha':Path(image['path']).write_bytes(b'changed')
            with patch.object(rgb_views,'decode_image_bit',side_effect=ValueError('injected undecodable source')):
                with self.assertRaises(RuntimeError):p._handle_motion('inspect_rgb',{'observation_id':ref['id'],'camera':'head'},self.observation)
                p._next_feedback={'cameras':['head'],'rois':{'head':[10,10,50,40]}}
                with self.assertRaises(RuntimeError):p._observation_message(self.observation)
            self.assertEqual(p.calls,0)


if __name__=='__main__':unittest.main()
