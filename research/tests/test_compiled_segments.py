"""The explicit-start compiler preserves native commands and marks nominal sources."""
import copy,json
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
import test_policy_pipeline as fixtures
from snowball.policy import EefAgentPolicy
from snowball.plans import PlanningStart,compile_segment
from snowball.trace import plain


class CompiledSegments(unittest.TestCase):
    setUp=fixtures.PolicyPipelineTests.setUp
    tearDown=fixtures.PolicyPipelineTests.tearDown

    def policy(self):
        def planner(**kw):
            start=np.asarray(kw.get('start_joints',np.zeros(6)),dtype=np.float32)
            return {'status':'Success','position':np.stack([start+.01,start+.14])}
        return EefAgentPolicy(action_spec=self.spec,env={},client=fixtures.Client([]),
            planner=planner,research=self.session),planner
    def targets(self,arm='left',jaw=None):
        values={'x':-.3 if arm=='left' else .3,'y':-.35,'z':.97,'pitch_deg':0,'roll_deg':0,'yaw_deg':0}
        if jaw is not None:values['gripper']=jaw
        return {arm+'_'+k:v for k,v in values.items()}

    def test_single_segment_is_bitwise_native_for_arm_jaw_dual_and_hold_goals(self):
        for targets in [self.targets(),{'left_gripper':0.},self.targets(jaw=0.),
                        {**self.targets(jaw=0.),**self.targets('right',jaw=.5)}]:
            with self.subTest(targets=targets):
                policy,planner=self.policy();policy._gripper_goals={'right':.2}
                start=PlanningStart.measured(policy,self.observation)
                before=(copy.deepcopy(policy._gripper_goals),copy.deepcopy(policy._last_targets))
                actual,_,_=compile_segment(policy,{'targets':targets},start,session=None,plan_from=planner)
                self.assertEqual(before,(policy._gripper_goals,policy._last_targets))
                expected=policy._handle_motion('move_eef',{'targets':targets,'note':'Golden native comparison'},self.observation).chunk
                self.assertEqual(len(actual.actions),len(expected.actions))
                for a,b in zip(actual.actions,expected.actions):
                    self.assertEqual(a.meta,b.meta)
                    for key in a.data:
                        self.assertEqual(a.data[key].dtype,b.data[key].dtype)
                        self.assertEqual(a.data[key].tobytes(),b.data[key].tobytes())

    def test_nominal_planning_never_registers_a_future_observation(self):
        policy,planner=self.policy();source=self.session.current_observation['id']
        start=PlanningStart.measured(policy,self.observation)
        first,_,_=compile_segment(policy,{'targets':self.targets(jaw=0.)},start,session=self.session,plan_from=planner)
        second_start=start.nominal(first,first.meta['full_plan_ref'])
        called=[]
        def explicit(**kw):called.append(kw['start_joints'].copy());return planner(**kw)
        compile_segment(policy,{'targets':self.targets()},second_start,session=self.session,plan_from=explicit)
        np.testing.assert_array_equal(called[0],first.actions[-1].data['left_arm_joint_state'])
        self.assertEqual(self.session.current_observation['id'],source)
        events=[json.loads(r[0]) for r in self.store.db.execute("SELECT payload FROM evidence WHERE kind='planning_result' ORDER BY sequence")]
        self.assertEqual([e['start_kind'] for e in events],['measured','nominal'])
        self.assertEqual(float(second_start.held['left_ee_joint_state'][0]),0.)

    def test_slowdown_is_explicit_bounded_and_cost_rejection_executes_nothing(self):
        policy,planner=self.policy();start=PlanningStart.measured(policy,self.observation)
        normal,_,_=compile_segment(policy,{'targets':self.targets()},start,session=None,plan_from=planner)
        slow,_,_=compile_segment(policy,{'targets':self.targets(),'speed_scale':.5},start,session=None,plan_from=planner)
        self.assertGreaterEqual(len(slow.actions),len(normal.actions))
        for speed in [True,0,1.01,float('nan')]:
            with self.assertRaises(ValueError):compile_segment(policy,{'targets':self.targets(),'speed_scale':speed},start,session=None,plan_from=planner)
        with self.assertRaisesRegex(ValueError,'max_duration_s'):
            compile_segment(policy,{'targets':self.targets(),'max_duration_s':.001},start,session=None,plan_from=planner)


if __name__=='__main__':unittest.main()
