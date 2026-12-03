"""Tracking limits stop dispatch, preserve actual prefix and require fresh motion."""
import copy,unittest
from types import SimpleNamespace
import test_execution as fixture
from snowball.execution import execute_chunk
from archive_fixtures import require_robodojo

require_robodojo()

from snowball.motion_core import MotionCore
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect.types import Observation

class TrackingWindow(unittest.TestCase):
    setUp=fixture.ExecutionTests.setUp
    tearDown=fixture.ExecutionTests.tearDown
    act=fixture.ExecutionTests.act

    def run_ratios(self,ratios,*,hz=25,probe=None,unknown=False):
        command={a+'_arm_joint_state':[.5]*6 for a in ('left','right')}
        command.update({a+'_ee_joint_state':[.0] for a in ('left','right')})
        self.chunk=SimpleNamespace(control_hz=hz,actions=[SimpleNamespace(data=copy.deepcopy(command),meta={}) for _ in ratios],meta={})
        if probe:self.chunk.meta['development_tracking_probe_after']=probe
        frames=[]
        def sample(step):
            state=copy.deepcopy(command);i=self.env.take_action_cnt[0]-1
            state['right_arm_joint_state'][0]-=ratios[i]*.05
            if unknown:state['right_arm_joint_state'][0]=None
            ref=self.trace.event('execution_frame',{'state':state},visibility='recorded_not_exposed');frames.append(ref['id'])
            return SimpleNamespace(state=state,extra={'evidence_id':ref['id']})
        result=execute_chunk(self.env,self.chunk,trace=self.trace,session=self.session,capture=sample,
            observation=self.observation,call_id='tracking_test',tracking_limits={a:[.05]*6 for a in ('left','right')},sample=sample)
        return result,self.session.last_receipt['data'],frames

    def test_persistent_loss_stops_window_not_episode_and_no_suffix_sent(self):
        result,r,frames=self.run_ratios([.1,5,5,5,6,7])
        self.assertEqual(result,(4,False));self.assertEqual(self.env.take_action_cnt[0],4)
        self.assertEqual(r['execution'],'partial');self.assertEqual(r['selected_command_coverage'],'partial')
        self.assertEqual(r['tracking']['status'],'interrupted');self.assertEqual(r['tracking']['trigger_sample'],frames[-1])
        self.assertEqual(len(r['command_refs']),4);self.assertEqual(r['unknown_command'],None)

    def test_single_transient_spike_does_not_abort_after_recovery(self):
        result,r,_=self.run_ratios([.1,5,.2,.1]);self.assertEqual(result,(4,False))
        self.assertEqual(r['tracking']['status'],'tracked');self.assertEqual(r['execution'],'complete')

    def test_late_endpoint_loss_is_unreached_even_without_persistence(self):
        result,r,_=self.run_ratios([.1,.1,5]);self.assertEqual(result,(3,False))
        self.assertEqual(r['tracking']['status'],'unreached')
        self.assertEqual(r['execution'],'complete');self.assertEqual(r['selected_command_coverage'],'complete')
        self.assertEqual(r['executed_actions'],r['planned_actions'])

    def test_unknown_sample_stops_without_inventing_arrival(self):
        result,r,_=self.run_ratios([.1]*4,unknown=True)
        self.assertEqual(result,(1,False));self.assertEqual(r['tracking']['status'],'unknown')
        self.assertEqual(r['execution'],'partial');self.assertIsNone(r['tracking']['last_ratio'])

    def test_time_window_scales_with_declared_control_rate(self):
        result,r,_=self.run_ratios([5]*10,hz=50)
        self.assertEqual(result,(6,False));self.assertEqual(r['tracking']['required_ticks'],6)

    def test_development_probe_is_tagged_not_natural_loss(self):
        result,r,_=self.run_ratios([.1]*10,probe=2)
        self.assertEqual(result,(2,False));self.assertEqual(r['tracking']['intervention'],'development_software_probe')
        self.assertEqual(r['stop_reason'],'development_tracking_probe');self.assertLess(r['tracking']['max_ratio'],4)

    def test_executed_ledger_and_jaws_remain_true_while_hold_is_blocked(self):
        result,r,_=self.run_ratios([5]*8)
        p=MotionCore.__new__(MotionCore);p._awaiting_confirmation=self.chunk.actions
        p._last_executed_action=None;p.resume_executed_gripper_goals=lambda x:None
        p.confirm_executed(result[0]);p.observe_execution_tracking(r)
        self.assertEqual(list(p._last_executed_action['right_arm_joint_state']),[.5]*6)
        self.assertEqual(list(p._last_executed_action['right_ee_joint_state']),[0.])
        p.action_spec=SimpleNamespace(control_hz=25);p._gripper_goals={};p._last_targets={};p._repair=lambda message:message
        self.assertIn('fresh move/plan',p._handle_motion('hold',{'seconds':.1},Observation(images={},state={})))
        p.observe_execution_tracking({'tracking':{'status':'tracked'},'executed_actions':0});self.assertTrue(p._requires_fresh_motion)
        p.observe_execution_tracking({'tracking':{'status':'unmonitored'},'executed_actions':1});self.assertTrue(p._requires_fresh_motion)
        p.observe_execution_tracking({'tracking':{'status':'tracked'},'executed_actions':1});self.assertFalse(p._requires_fresh_motion)

if __name__=='__main__':unittest.main()
