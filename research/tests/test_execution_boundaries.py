"""Operator stops cannot masquerade as complete; cached commands remain immutable."""
import json
import unittest
import numpy as np
from types import SimpleNamespace
from snowball.execution import execute_chunk,decide_while_frozen
import test_execution as f


class ExecutionBoundaries(unittest.TestCase):
    setUp=f.ExecutionTests.setUp
    tearDown=f.ExecutionTests.tearDown
    act=f.ExecutionTests.act
    capture=f.ExecutionTests.capture
    run_chunk=f.ExecutionTests.run_chunk

    def test_stop_before_any_command_and_mid_chunk_are_partial(self):
        (self.trace.root/'STOP').write_text('User stop')
        self.assertEqual(self.run_chunk(),(0,True))
        self.assertEqual(self.session.last_receipt['data']['execution'],'partial')
        self.assertEqual(self.session.last_receipt['data']['stop_reason'],'operator_stop')
        (self.trace.root/'STOP').unlink()
        def stop_after_one(action):
            self.act(action);(self.trace.root/'STOP').write_text('User stop')
        self.env.take_action=stop_after_one
        self.assertEqual(self.run_chunk(),(1,True))
        data=self.session.last_receipt['data']
        self.assertEqual(data['execution'],'partial');self.assertIsNone(data['unknown_command'])
        self.assertEqual(data['accepted_actions'],1)

    def test_backend_cannot_mutate_the_reviewed_command_arrays(self):
        array=np.arange(6,dtype=np.float32);self.chunk.actions[0].data={'left_arm_joint_state':array}
        def mutating_backend(data):
            if 'left_arm_joint_state' in data:data['left_arm_joint_state'][:]=-999
            self.act(data)
        self.env.take_action=mutating_backend
        self.run_chunk();np.testing.assert_array_equal(array,np.arange(6,dtype=np.float32))

    def test_unknown_body_sample_stops_even_on_last_tick_and_is_not_complete(self):
        self.chunk.control_hz=25
        self.chunk.actions=self.chunk.actions[:1]
        self.chunk.actions[0].data={'left_arm_joint_state':np.zeros(6)}
        def invalid(step,expose):
            frame=self.capture(step,expose)
            return SimpleNamespace(extra=frame.extra,state={'left_arm_joint_state':np.full(6,np.nan)})
        self.assertEqual(execute_chunk(self.env,self.chunk,trace=self.trace,session=self.session,
            capture=invalid,observation=self.observation,call_id='one',tracking_limits={'left':[.05]*6}),(1,False))
        receipt=self.session.last_receipt['data'];self.assertEqual(receipt['execution'],'partial')
        self.assertEqual(receipt['stop_reason'],'body_measurement_unknown');self.assertIsNone(receipt['unknown_command'])

    def test_normal_ticks_use_body_sampler_without_any_RGB_capture(self):
        samples=[];images=[]
        def sample(step):samples.append(step);return self.capture(step,False)
        def rgb(*a,**kw):images.append(kw);raise AssertionError('RGB must not be acquired on a normal tick')
        self.assertEqual(execute_chunk(self.env,self.chunk,trace=self.trace,session=self.session,
            capture=rgb,sample=sample,observation=self.observation,call_id='local'),(3,False))
        self.assertEqual(len(samples),3);self.assertFalse(images)
        self.assertEqual(self.session.last_receipt['data']['tick_capture_mode'],'proprioception_only')

    def test_sampling_fault_seals_receipt_before_one_RGB_attempt_without_retrying_actions(self):
        images=[]
        def failed(step):raise ValueError('synthetic telemetry failure')
        def fault_rgb(step):
            self.assertEqual(self.session.last_receipt['data']['executed_actions'],1)
            ref=self.session.evidence('observation',{'after_receipt':self.session.last_receipt['id'],'images':{},'state':{}})
            images.append(ref['id']);return SimpleNamespace(extra={'evidence_id':ref['id']})
        with self.assertRaises(ValueError):execute_chunk(self.env,self.chunk,trace=self.trace,session=self.session,
            capture=self.capture,sample=failed,failure_capture=fault_rgb,observation=self.observation,call_id='one')
        self.assertEqual(self.env.take_action_cnt[0],1);self.assertEqual(len(images),1)
        self.assertEqual(self.session.last_receipt['data']['execution'],'partial')
        self.assertIsNone(self.session.last_receipt['data']['unknown_command'])

    def test_unknown_command_stays_unknown_after_fault_RGB(self):
        def interrupted(action):self.act(action);raise RuntimeError('synthetic in-flight failure')
        self.env.take_action=interrupted;images=[]
        def fault(step):
            images.append(self.session.last_receipt['data']['unknown_command']);return self.capture(step,False)
        with self.assertRaises(RuntimeError):execute_chunk(self.env,self.chunk,trace=self.trace,session=self.session,
            capture=self.capture,failure_capture=fault,observation=self.observation,call_id='one')
        self.assertEqual(len(images),1);self.assertTrue(images[0])
        self.assertEqual(self.session.last_receipt['data']['execution'],'outcome_unknown')
        self.assertEqual(self.env.take_action_cnt[0],1)

    def test_missing_binding_readback_stops_before_dispatch_and_seals_failure_receipt(self):
        self.session.attachment['left']={'state':'visually_supported','tool':'mallet'}
        self.chunk.actions[0].data={'left_ee_joint_state':np.array([1.],dtype=np.float32)}
        self.chunk.actions[-1].data={'left_ee_joint_state':np.array([1.],dtype=np.float32)}
        with self.assertRaisesRegex(ValueError,'Unknown normalized gripper channel'):self.run_chunk()
        self.assertEqual(self.env.take_action_cnt[0],0)
        data=self.session.last_receipt['data'];self.assertEqual(data['executed_actions'],0)
        self.assertEqual(data['execution'],'partial');self.assertEqual(data['failure_type'],'ValueError')

    def test_deliberation_clock_guard_rejects_asynchronous_physics_before_dispatch(self):
        self.assertIs(decide_while_frozen(self.env,lambda:self.chunk),self.chunk)
        for which in ('physics','control'):
            def moved():
                if which=='physics':self.env.sim.sim.current_time_step_index+=1
                else:self.env.take_action_cnt[0]+=1
                return self.chunk
            with self.assertRaisesRegex(RuntimeError,'no returned action may execute'):decide_while_frozen(self.env,moved)


if __name__=='__main__':unittest.main()
