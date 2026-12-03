"""Cached commands, observed gates and recovery; no model or simulator calls."""
import copy,json,unittest
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import test_policy_pipeline as f
from test_stages import stage
from snowball.policy import EefAgentPolicy
from snowball import plans
from snowball.perception import RGB_ONLY
from snowball.trace import plain
from snowball.robodojo_adapter import canonical_state
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF import pose


class CachedPlans(unittest.TestCase):
    setUp=f.PolicyPipelineTests.setUp
    tearDown=f.PolicyPipelineTests.tearDown

    def policy(self):
        self.session.perception=RGB_ONLY;self.starts=[];self.live=self.observation;self.sent=[];self.bad_gap=False
        outer=self
        class Planner:
            def plan_from(self,*,arm,target_pose,start_joints):
                outer.starts.append(np.array(start_joints));v=pose.pose_to_values(target_pose)
                q=np.asarray([v['x']-(-.3 if arm=='left' else .3),v['y']+.35,v['z']-.95,
                    *np.deg2rad([v[k] for k in ('pitch_deg','roll_deg','yaw_deg')])],dtype=np.float32)
                return {'status':'Success','position':np.asarray([q])}
            def __call__(self,*,arm,target_pose):return self.plan_from(arm=arm,target_pose=target_pose,start_joints=np.zeros(6,dtype=np.float32))
            def flange(self,arm,q):
                return pose.values_to_pose(dict(x=(-.3 if arm=='left' else .3)+float(q[0]),y=-.35+float(q[1]),z=.95+float(q[2]),pitch_deg=float(np.rad2deg(q[3])),roll_deg=float(np.rad2deg(q[4])),yaw_deg=float(np.rad2deg(q[5]))))
        self.capture(0,True)
        return EefAgentPolicy(action_spec=self.spec,env={'L4_INSPECT_DEPTH':'off'},client=f.Client([]),planner=Planner(),research=self.session,
            path_validator=lambda *_:{'status':'PASS','minimum_cross_arm_gap_m':.1})

    def capture(self,step,expose):
        data={'state':plain(self.live.state),'dependencies':dict(self.session.dependencies),
            'env_step':sum(len(c.actions) for c in self.sent),
            'capture_timing':{'physics_step_after':10*sum(len(c.actions) for c in self.sent)},
            'canonical_state':canonical_state(plain(self.live.state),{},'x5'),
            'measured_finger_joints_m':{'left':[.05,.05] if self.bad_gap else [.02,.02],'right':[.04,.04]},
            'after_receipt':self.session.last_receipt['id'] if self.session.last_receipt else None}
        ref=self.session.evidence('observation',data)
        self.live=replace(self.live,step=step,extra={'evidence_id':ref['id']});self.observation=self.live
        return self.live

    def native(self,chunk,before):
        self.sent.append(copy.deepcopy(chunk))
        state={**before.state,**chunk.actions[-1].data}
        for arm,detail in chunk.meta['trace']['arms'].items():
            if detail.get('target_pose') is not None:state[arm+'_ee_pose']=np.array(detail['target_pose'])
        self.live=replace(before,state=state)
        self.session.evidence('receipt',{'plan':plain(chunk.meta),'execution':'complete','executed_actions':len(chunk.actions),
            'unknown_command':None,'before_observation':before.extra['evidence_id']})
        return len(chunk.actions),False

    def prepare(self,p,values):return plans.prepare(p,{'stages':values},self.observation)
    def execute(self,p,rec,**kw):return plans.execute(p,rec,self.observation,session=self.session,capture=self.capture,execute_chunk=self.native,call_id='approval',**kw)

    def test_close_then_probe_is_one_plan_and_never_replans(self):
        p=self.policy();a=stage(jaw=0);a['targets']={'left_gripper':0};a['expect_fingers_m']={'left':[0,.04]}
        preview=self.prepare(p,[a,stage(z=.98,observe=True)])
        self.assertEqual(preview['committed_count'],2);self.assertFalse(self.sent)
        self.assertFalse(p._gripper_goals);self.assertFalse(p._last_targets)
        rec=plans.admit(p,{'plan_id':preview['plan_id']},self.observation).plan
        hashes=rec['command_hashes'];count=len(self.starts)
        final,stop=self.execute(p,rec)
        self.assertFalse(stop);self.assertEqual(len(self.sent),2);self.assertEqual(len(self.starts),count)
        self.assertEqual([plans.commands_hash(c.actions) for c in self.sent],hashes)
        self.assertEqual(self.sent[1].meta['join_anchor_actions'],1)
        self.assertEqual(float(self.sent[1].actions[0].data['left_ee_joint_state'][0]),0.)
        self.assertEqual(p._gripper_goals['left'],0.);self.assertEqual(p.calls,0)
        self.assertEqual(final.extra['evidence_id'],self.session.current_observation['id'])
        with self.assertRaises(ValueError):plans.admit(p,{'plan_id':preview['plan_id']},final)

    def test_stale_body_receipt_goal_and_observation_never_execute(self):
        p=self.policy()
        for change in ('goal','body','receipt','physical_state'):
            preview=self.prepare(p,[stage(observe=True)])
            if change=='goal':p._gripper_goals['left']=.8
            elif change=='body':self.session.dependencies['body']='changed'
            elif change=='receipt':self.session.evidence('receipt',{'execution':'complete'})
            else:
                self.live=replace(self.live,state={**self.live.state,'left_arm_joint_state':np.ones(6)})
                self.capture(self.observation.step+1,True)
            with self.assertRaises(ValueError):plans.admit(p,{'plan_id':preview['plan_id']},self.observation)
        self.assertFalse(self.sent)

    def test_finger_gate_fails_without_claiming_grasp_and_discards_tail(self):
        p=self.policy();a=stage(jaw=0);a['targets']={'left_gripper':0};a['expect_fingers_m']={'left':[0,.04]}
        preview=self.prepare(p,[a,stage(observe=True)]);rec=plans.admit(p,{'plan_id':preview['plan_id']},self.observation).plan
        self.bad_gap=True;self.execute(p,rec)
        self.assertEqual(len(self.sent),1);self.assertIsNone(p._next_feedback)
        result=json.loads(p._messages[-1]['content']);self.assertEqual(result['return_reason'],'measured_finger_deviation')
        self.assertTrue(result['remaining_commands_discarded'])

    def test_first_command_admission_and_operator_stop_execute_zero(self):
        for reason in ('offset','stop'):
            p=self.policy();preview=self.prepare(p,[stage(observe=True)])
            rec=plans.admit(p,{'plan_id':preview['plan_id']},self.observation).plan
            if reason=='offset':self.live=replace(self.live,state={**self.live.state,'left_arm_joint_state':np.ones(6)})
            else:(self.trace.root/'STOP').write_text('stop')
            _,stop=self.execute(p,rec);self.assertFalse(self.sent)
            self.assertEqual(stop,reason=='stop')

    def test_preview_path_is_computed_from_commands_and_includes_start(self):
        p=self.policy();preview=self.prepare(p,[stage(z=.98,observe=True)])
        path=preview['stages'][0]['path_samples']['left']
        self.assertEqual(path['samples'][0]['command_index'],-1)
        self.assertGreater(path['position_path_m'],0)
        self.assertLess(path['end_command_target_position_error_m'],1e-5)

    def test_plan_schema_available_for_rgb_only_and_old_entry_removed(self):
        p=self.policy();names={t['function']['name'] for t in p._build_tools(self.spec)}
        self.assertTrue({'plan_motion','execute_plan','inspect_rgb'}<=names)
        self.assertNotIn('move_eef_stages',names);self.assertNotIn('inspect_surface',names)

    def test_overlay_same_turn_preserves_numeric_plan_and_admission(self):
        import hashlib
        from snowball.perception import RGBD_CALIBRATED
        from PIL import Image
        from snowball.media import supplied_views

        policy = self.policy()
        stage_spec = stage(z=.98, observe=True)
        baseline = self.prepare(policy, [stage_spec])
        old = policy._compiled_plan
        camera = 'cam_head'
        image = self.trace.root / 'head.jpg'
        Image.new('RGB', (320, 240)).save(image)
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        self.session.perception = RGBD_CALIBRATED
        self.session.decision_learning = True
        from snowball import decision_learning
        self.session.manager.decision_question = {'id': 'dq_preview'}
        decision_learning.note_delivery(self.session, {
            'native_attempt_id': 'preview-read', 'decision_question_input': {'id': 'dq_preview', 'sha256': 'input'},
            'decision_question_retained': True}, 1)
        self.session.current_observation['data'].update(
            images={camera: {'path': str(image), 'sha256': digest}},
            body_visual_reference={'views': {camera: {
                'image_sha256': digest, 'resolution_wh': [320, 240],
                'intrinsics_K': [[140, 0, 160], [0, 140, 120], [0, 0, 1]],
                'world_to_optical_ros': np.eye(4).tolist()}}})
        outcome = policy._dispatch_motion('plan_motion', {'stages': [stage_spec],
                                                         'preview_camera': camera}, self.observation)
        self.assertIsNone(outcome.chunk)
        output = json.loads(outcome.tool_result[0]['text'])
        for key in ('stages', 'execution_windows', 'committed_count'):
            self.assertEqual(output[key], baseline[key])
        self.assertEqual(policy._compiled_plan['command_hashes'], old['command_hashes'])
        views = supplied_views([policy._tool_result('preview', outcome.tool_result)])
        self.assertEqual(views[0]['temporal_role'], 'robot_plan_preview')
        self.assertEqual(views[0]['command_sha256'], old['command_hashes'])
        self.assertEqual(output['image_preview']['status'], 'rendered')
        self.assertFalse(self.sent)
        decision_learning.note_delivery(self.session, {'native_attempt_id': 'approval',
            'decision_question_retained': True}, 2)
        use = {'id': 'dq_preview', 'branch': 'confirmed', 'observed': 'The marked point is in view.',
               'changed_choice': True}
        selected = policy._dispatch_motion('execute_plan', {'plan_id': output['plan_id'],
            'decision_question_use': use}, self.observation).chunk
        self.assertEqual(selected.plan['command_hashes'], old['command_hashes'])
        self.assertEqual(self.session.store.evidence_payload(selected.plan['decision_question_use'])['id'], 'dq_preview')
        self.assertFalse(self.sent)

    def test_no_calibration_keeps_numeric_preview_and_executable_plan(self):
        policy = self.policy()
        outcome = policy._dispatch_motion('plan_motion', {'stages': [stage(z=.98, observe=True)],
                                                         'preview_camera': 'cam_head'}, self.observation)
        self.assertIsNone(outcome.chunk)
        output = json.loads(outcome.tool_result)
        self.assertEqual(output['image_preview']['reason'], 'no_camera_calibration')
        self.assertEqual(plans.admit(policy, {'plan_id': output['plan_id']}, self.observation)
                         .plan['source_observation'], self.observation.extra['evidence_id'])

    def test_actual_act_dispatch_reviews_preview_before_cached_execution(self):
        p=self.policy()
        class Client:
            def complete(self,messages,tools):
                if not hasattr(self,'pid'):
                    self.pid=None;call=f.call('plan_motion',{'stages':[stage(observe=True)]})
                else:
                    preview=json.loads(messages[-1]['content']);call=f.call('execute_plan',{'plan_id':preview['plan_id']})
                return {'choices':[{'message':{'role':'assistant','tool_calls':[call]},'finish_reason':'tool_calls'}]}
        p._client=Client();chunk=p.act(self.observation)
        self.assertIsInstance(chunk,plans.PlanExecution);self.assertEqual(p.calls,2);self.assertFalse(self.sent)

    def test_partial_and_external_end_never_continue(self):
        p=self.policy();preview=self.prepare(p,[stage(),stage(observe=True)])
        rec=plans.admit(p,{'plan_id':preview['plan_id']},self.observation).plan
        original=self.native
        def partial(chunk,obs):
            original(chunk,obs);self.session.last_receipt['data']['execution']='partial';return 1,False
        plans.execute(p,rec,self.observation,session=self.session,capture=self.capture,execute_chunk=partial,call_id='approval')
        self.assertEqual(len(self.sent),1)
        p=self.policy();preview=self.prepare(p,[stage(),stage(observe=True)])
        rec=plans.admit(p,{'plan_id':preview['plan_id']},self.observation).plan
        _,stop=self.execute(p,rec,execution_ended=lambda:bool(self.sent))
        self.assertTrue(stop);self.assertEqual(len(self.sent),1)

    def test_four_stages_have_no_fixed_two_stage_or_jaw_limit(self):
        p=self.policy();values=[stage(jaw=0) for _ in range(4)];values[-1]['observe_after']=True
        preview=self.prepare(p,values);self.assertEqual(preview['committed_count'],4)
        first=copy.deepcopy(values);first[0]['observe_after']=True
        preview=self.prepare(p,first);self.assertEqual(preview['committed_count'],1)

    def test_tampered_command_metadata_rejected_and_consumed(self):
        p=self.policy();preview=self.prepare(p,[stage(observe=True)])
        p._compiled_plan['chunks'][0].actions[0].meta['request_stop']=True
        with self.assertRaises(RuntimeError):plans.admit(p,{'plan_id':preview['plan_id']},self.observation)
        self.assertIsNone(p._compiled_plan);self.assertFalse(self.sent)

    def test_undelivered_navigation_cannot_be_declared_as_adopted_experience(self):
        from snowball.harness_tools import validate_experience
        p=self.policy();self.session.manager.default_versions['not-delivered']=12
        declaration={'experience_basis':[{'level':'knowledge','id':'not-delivered','revision':12}]}
        with self.assertRaises(ValueError):validate_experience(self.session,declaration)
        self.session._actor_prefix_deliveries={('not-delivered',12)}
        validate_experience(self.session,declaration)

    def test_close_and_open_propagate_every_cached_jaw_command_without_latching_preview(self):
        for target,previous in [(0.,1.),(1.,0.)]:
            p=self.policy();p._gripper_goals={'left':previous}
            a=stage(jaw=target);a['targets']={'left_gripper':target}
            preview=self.prepare(p,[a,stage(z=.98,observe=True)])
            self.assertEqual(p._gripper_goals['left'],previous)
            rec=plans.admit(p,{'plan_id':preview['plan_id']},self.observation).plan
            self.assertTrue(all(float(c.data['left_ee_joint_state'][0])==target for c in rec['chunks'][1].actions))
            self.execute(p,rec);self.assertEqual(p._gripper_goals['left'],target)

    def test_nominal_residual_over_tolerance_refused_before_execution(self):
        p=self.policy();original=p._planner.plan_from
        def biased(**kw):
            result=original(**kw);result['position'][:,0]+=.02;return result
        p._planner.plan_from=biased
        with self.assertRaisesRegex(ValueError,'Nominal end-command residual'):
            self.prepare(p,[stage(observe=True)])
        self.assertFalse(self.sent);self.assertFalse(p._gripper_goals)

    def test_full_configuration_finger_range_is_explicitly_unchecked(self):
        p=self.policy();p._planner.finger_limits={'left':{'joint7':[0,.044],'joint8':[0,.044]}}
        a=stage(jaw=0);a['targets']={'left_gripper':0};a['expect_fingers_m']={'left':[0,.044]}
        preview=self.prepare(p,[a,stage(z=.98,observe=True)])
        self.assertEqual(preview['stages'][0]['unchecked_jaw_continuations'],['left'])
        rec=plans.admit(p,{'plan_id':preview['plan_id']},self.observation).plan
        self.execute(p,rec);result=json.loads(p._messages[-1]['content'])
        self.assertEqual(result['stages'][0]['finger_checks']['left']['status'],'unchecked_configuration_range_only')

    def test_hidden_host_boundary_causes_use_one_model_visible_reason(self):
        from unittest.mock import patch
        from snowball.perception import RGBD_CALIBRATED
        packets=[]
        for label in ('native_terminal','environment_step_limit','generic_host_boundary'):
            if packets:self.tearDown();self.setUp()
            p=self.policy()
            with patch.object(plans.uuid,'uuid4',return_value=SimpleNamespace(hex='fixed')):
                preview=self.prepare(p,[stage(),stage(z=.98,observe=True)])
            rec=plans.admit(p,{'plan_id':preview['plan_id']},self.observation).plan
            self.execute(p,rec,execution_ended=lambda:bool(self.sent))
            packet=p._messages[-1]['content'];self.assertNotIn(label,packet)
            self.assertEqual(json.loads(packet)['return_reason'],'host_stop');packets.append(packet)
        self.assertEqual(packets[0],packets[1]);self.assertEqual(packets[1],packets[2])

    def test_entry_rounding_epsilon_does_not_allow_a_large_jump(self):
        p=self.policy();preview=self.prepare(p,[stage(z=.98,observe=True)])
        chunk=p._compiled_plan['chunks'][0];q=np.asarray(chunk.actions[0].data['left_arm_joint_state'],dtype=float)
        cap=np.asarray(p._arm_step_limits['left'])
        obs=replace(self.observation,state={**self.observation.state,'left_arm_joint_state':q-cap-1e-8})
        self.assertIsNone(plans.entry_check(p,chunk,obs))
        obs=replace(obs,state={**obs.state,'left_arm_joint_state':q-cap-2e-6})
        self.assertEqual(plans.entry_check(p,chunk,obs),'cached_first_command_too_far')


if __name__=='__main__':unittest.main()
