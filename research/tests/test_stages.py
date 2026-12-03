"""Observable boundaries of optional stages; no model or simulator calls."""
import copy
import json
import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np

import test_policy_pipeline as fixtures
from snowball.deployment import DEPLOYMENT_ROOT
from snowball.policy import EefAgentPolicy
from snowball import stages
from snowball.trace import plain
from snowball.robodojo_adapter import canonical_state
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF import pose


def stage(z=.95, jaw=None, observe=False):
    targets={'left_'+k:v for k,v in dict(x=-.3,y=-.35,z=z,pitch_deg=0,roll_deg=0,yaw_deg=0).items()}
    if jaw is not None:targets['left_gripper']=jaw
    return {'targets':targets,'observe_after':observe,'expect_note':'Expected body pose; object response remains to be seen',
            'max_position_error_m':.005,'max_orientation_error_deg':2.}


class Stages(unittest.TestCase):
    setUp=fixtures.PolicyPipelineTests.setUp
    tearDown=fixtures.PolicyPipelineTests.tearDown

    def policy(self):
        self.live=np.zeros(6);self.starts=[]
        state=plain(self.observation.state)
        ref=self.session.evidence('observation',{'state':state,'dependencies':self.deps,
            'canonical_state':canonical_state(state,{},'x5')})
        self.observation=replace(self.observation,extra={'evidence_id':ref['id']})
        def planner(**kwargs):
            self.starts.append(self.live.copy())
            return {'status':'Success','position':np.array([self.live+.01])}
        return EefAgentPolicy(action_spec=self.spec,env={},client=fixtures.Client([]),planner=planner,research=self.session)

    def validate(self,values):return stages.validate({'stages':values},self.policy()._parse_targets)

    def test_jaw_always_stops_and_longer_intent_does_not_extend_commitment(self):
        p=self.validate([stage(jaw=0,observe=True),stage(z=.98),stage(z=1.1)])
        self.assertEqual(p['committed_count'],1)
        p=self.validate([stage(jaw=0),stage(z=.98),stage(z=1.1,jaw=1)])
        self.assertEqual(p['committed_count'],1)
        p=self.validate([stage(),stage(z=.98),stage(z=1.1),stage(z=1.2)])
        self.assertEqual(p['committed_count'],2)

    def test_no_fake_future_start_or_second_inference_and_per_stage_receipts(self):
        policy=self.policy();observed=self.observation
        def capture(step,expose):
            nonlocal observed
            data={'state':plain(observed.state),'dependencies':self.deps,'after_receipt':self.session.last_receipt['id'],
                  'canonical_state':canonical_state(plain(observed.state),{},'x5'),
                  'measured_finger_joints_m':{'left':[.02,.02],'right':[.044,.044]}}
            ref=self.session.evidence('observation',data)
            observed=replace(observed,step=step,extra={'evidence_id':ref['id']})
            return observed
        def execute(chunk,before):
            nonlocal observed
            self.live=np.asarray(chunk.actions[-1].data['left_arm_joint_state'])+.001
            values=policy._measured_values(before,'left')
            values.update({k.removeprefix('left_'):v for k,v in chunk.meta['stage_arguments']['targets'].items() if k.startswith('left_')})
            observed=replace(before,state={**before.state,'left_arm_joint_state':self.live.copy(),
                'left_ee_pose':pose.values_to_pose(values)})
            self.session.evidence('receipt',{'plan':chunk.meta,'execution':'complete','executed_actions':len(chunk.actions),
                'before_observation':before.extra['evidence_id'],'unknown_command':None,
                'intent':'synthetic_stage','call_id':'one_actor'})
            return len(chunk.actions),False
        plan=stages.validate({'stages':[stage(),stage(z=.97,observe=True),stage(z=1.1)]},policy._parse_targets)
        self.session.evidence('policy_decision',{'tool':'move_eef_stages','arguments':{'stages':plan['stages']},
            'call_id':'one_actor','observation_id':observed.extra['evidence_id']})
        final,stop=stages.execute(policy,plan,observed,session=self.session,capture=capture,execute_chunk=execute,call_id='one_actor')
        self.assertFalse(stop);self.assertEqual(len(self.starts),2)
        np.testing.assert_allclose(self.starts[0],0);np.testing.assert_allclose(self.starts[1],.011)
        self.assertEqual(policy.calls,0)  # this function never invokes the model
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM evidence WHERE kind='receipt'").fetchone()[0],3)
        packet=json.loads(policy._messages[-1]['content'])
        self.assertEqual(len(packet['remaining_proposals']),1)
        self.assertEqual(final.extra['evidence_id'],packet['stages'][-1]['post_observation'])
        refs=[json.loads(line) for line in (self.trace.root/'events.jsonl').read_text().splitlines()]
        decisions=[json.loads(Path(r['path']).read_text())['payload'] for r in refs if r['kind']=='stage_request']
        self.assertEqual({r['decision_source_observation_id'] for r in decisions},{self.observation.extra['evidence_id']})
        self.assertNotEqual(decisions[1]['decision_source_observation_id'],decisions[1]['planning_start_observation_id'])
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM evidence WHERE kind='policy_decision'").fetchone()[0],1)
        from experiment_monitor import update_public
        meter={'through':self.receipt['sequence'],'tools':{},'call_tools':{},'physical_steps':{},'questions':{},'query_views':[],
               'knowledge_updates':0,'case_updates':0,'manager_rejections':{}}
        update_public(self.trace.root,meter)
        self.assertEqual(meter['tools'],{'move_eef_stages':1})
        from snowball.episode_index import build
        (self.trace.root/'cli_calls.jsonl').write_text(json.dumps({'attempt_id':'one_actor','role':'policy',
            'state':'turn_complete','time':0.,'native_completed_turns':1})+'\n')
        index=build(self.trace.root)
        self.assertEqual(index['accounting']['online_tools'],{'move_eef_stages':1})
        self.assertEqual(index['accounting']['mapped_completed_decisions'],1)

    def test_partial_never_advances_or_discards_interrupted_target(self):
        policy=self.policy();plan=stages.validate({'stages':[stage(),stage(z=.97)]},policy._parse_targets)
        def execute(chunk,obs):
            self.session.evidence('receipt',{'execution':'partial','executed_actions':1,'plan':chunk.meta})
            return 1,False
        def capture(step,expose):
            self.session.evidence('observation',{'state':plain(self.observation.state)})
            return replace(self.observation,step=step)
        stages.execute(policy,plan,self.observation,session=self.session,capture=capture,execute_chunk=execute,call_id='one')
        self.assertEqual(len(self.starts),1)
        result=json.loads(policy._messages[-1]['content'])
        self.assertEqual(result['return_reason'],'execution_partial_or_unknown')
        self.assertEqual(result['remaining_proposals'],plan['stages'])

    def test_finger_disagreement_is_measured_without_claiming_grasp_failure(self):
        policy=self.policy();first=stage(jaw=0);first['expect_fingers_m']={'left':[.03,.04]}
        plan=stages.validate({'stages':[first,stage(z=.97)]},policy._parse_targets)
        calls=[]
        def execute(chunk,obs):
            calls.append(1);self.session.evidence('receipt',{'execution':'complete','plan':chunk.meta})
            return len(chunk.actions),False
        def capture(step,expose):
            state=plain(self.observation.state)
            self.session.evidence('observation',{'canonical_state':canonical_state(state,{},'x5'),
                'measured_finger_joints_m':{'left':[.01,.01]}})
            return replace(self.observation,step=step)
        stages.execute(policy,plan,self.observation,session=self.session,capture=capture,execute_chunk=execute,call_id='one')
        self.assertEqual(len(calls),1)
        self.assertEqual(json.loads(policy._messages[-1]['content'])['return_reason'],'measured_finger_deviation')

    def test_render_identity_is_derived_and_not_physical_support(self):
        from PIL import Image
        from snowball.body_visual import BodyVisualReference
        from snowball.information import source_view
        import hashlib
        path=Path(self.temp.name)/'rgb.jpg';Image.new('RGB',(640,480)).save(path)
        state=plain(self.observation.state)
        data={'state':state,'measured_finger_joints_m':{'left':[.04,.04],'right':[.04,.04]},
            'images':{'head':{'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}},
            'body_visual_reference':{'views':{'head':{'intrinsics_K':[[400,0,320],[0,400,240],[0,0,1]],
                'world_to_optical_ros':np.eye(4).tolist()}}}}
        plan=self.validate([stage()])
        self.session.evidence('observation',data)
        body=BodyVisualReference((DEPLOYMENT_ROOT / 'RoboDojo/Assets/Robots/x5/X5A.urdf'),.1501)
        parts=body.preview(self.session,plan,'head')
        reference=json.loads(parts[1]['text'].removeprefix('RGB_REFERENCE '))
        self.assertEqual(reference['temporal_role'],'robot_plan_preview')
        self.assertEqual(self.session.current_observation['data'],data)
        self.assertFalse(self.store.db.execute("SELECT 1 FROM evidence WHERE kind='robot_plan_preview'").fetchone())
        with self.assertRaises(ValueError):source_view('robot_plan_preview',reference)

    def test_missing_tolerance_and_partial_poses_rejected_before_any_planning(self):
        policy=self.policy();bad=stage();bad.pop('max_position_error_m')
        with self.assertRaises(ValueError):stages.validate({'stages':[bad,stage()]},policy._parse_targets)
        bad=stage();bad['targets'].pop('left_yaw_deg')
        with self.assertRaises(ValueError):stages.validate({'stages':[bad]},policy._parse_targets)
        self.assertFalse(self.starts)

    def test_changed_or_missing_before_contract_and_body_never_self_certify(self):
        state=plain(self.observation.state)
        before={'dependencies':self.deps,'canonical_state':canonical_state(state,{},'x5')}
        receipt={'execution':'complete','plan':{'trace':{'arms':{'left':{'target_pose':state['left_ee_pose']}}}}}
        for broken in ({}, {**before,'dependencies':{**self.deps,'body':'other'}},
                       {**before,'canonical_state':{**before['canonical_state'],'coordinate_contract':{'id':'other'}}}):
            self.assertEqual(stages.measured_check(stage(),receipt,broken,before,require_arrival=True),'body_comparison_unknown')

    def test_natural_checkpoint_does_not_require_automatic_continuation_tolerance(self):
        state=plain(self.observation.state);body={'dependencies':self.deps,'canonical_state':canonical_state(state,{},'x5')}
        receipt={'execution':'complete','plan':{'trace':{'arms':{'left':{'target_pose':state['left_ee_pose']}}}}}
        value=stage();value.pop('max_position_error_m');value.pop('max_orientation_error_deg')
        self.assertIsNone(stages.measured_check(value,receipt,body,body,require_arrival=False))
        self.assertEqual(stages.measured_check(value,receipt,body,body,require_arrival=True),'arrival_tolerance_not_declared')

    def test_single_stage_uses_exact_existing_motion_commands(self):
        policy=self.policy();value=stage(z=.97,jaw=0,observe=True)
        direct=policy._handle_motion('move_eef',{'targets':value['targets'],'note':value['expect_note']},self.observation)
        expected=[plain(a.data) for a in direct.chunk.actions]
        policy=self.policy();plan=stages.validate({'stages':[value]},policy._parse_targets);seen=[]
        def execute(chunk,obs):
            seen.extend(plain(a.data) for a in chunk.actions)
            self.session.evidence('receipt',{'execution':'complete','plan':chunk.meta})
            return len(chunk.actions),False
        def capture(step,expose):
            state=plain(self.observation.state)
            self.session.evidence('observation',{'dependencies':self.deps,'canonical_state':canonical_state(state,{},'x5')})
            return replace(self.observation,step=step)
        stages.execute(policy,plan,self.observation,session=self.session,capture=capture,execute_chunk=execute,call_id='one')
        self.assertEqual(seen,expected)
        from snowball.action_digest import digest
        receipt=self.session.last_receipt['data']
        declaration=digest(receipt)['decision_provenance']['stage_constraints']
        self.assertEqual(declaration,{k:value[k] for k in ('observe_after','expect_note','max_position_error_m','max_orientation_error_deg')})


if __name__=='__main__':unittest.main()
