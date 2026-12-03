"""A long cached plan may contain separately bounded actor-approved windows."""
import unittest
from unittest.mock import patch
import numpy as np
import test_cached_plans as f
from test_stages import stage
from snowball import plans


class ExecutionWindows(unittest.TestCase):
    setUp=f.CachedPlans.setUp
    tearDown=f.CachedPlans.tearDown
    policy=f.CachedPlans.policy
    capture=f.CachedPlans.capture
    native=f.CachedPlans.native
    prepare=f.CachedPlans.prepare

    def small_cap(self):
        p=self.policy();p._max_duration_s=.16
        p._arm_step_limits={arm:np.full(6,.01) for arm in ('left','right')}
        return p

    def test_total_plan_can_exceed_cap_when_each_observation_window_fits(self):
        p=self.small_cap();preview=self.prepare(p,[stage(z=.98,observe=True),stage(z=1.01,observe=True)])
        self.assertGreater(preview['full_duration_s'],preview['window_duration_cap_s'])
        self.assertEqual(len(preview['execution_windows']),2)
        self.assertTrue(all(w['actions']<=p._max_steps for w in preview['execution_windows']))
        self.assertEqual(sum(w['actions'] for w in preview['execution_windows']),sum(s['actions'] for s in preview['stages']))

    def test_background_stage_RGB_does_not_reset_actor_observation_budget(self):
        p=self.small_cap()
        with self.assertRaisesRegex(ValueError,'Continuous execution before the next actor observation'):
            self.prepare(p,[stage(z=.98),stage(z=1.01,observe=True)])
        self.assertFalse(self.sent);self.assertIsNone(p._compiled_plan)

    def test_oversized_preview_rejects_without_issuing_handle_or_truncating_constraints(self):
        p=self.policy()
        with patch.object(plans,'MAX_PREVIEW_BYTES',256):
            with self.assertRaisesRegex(ValueError,'No preview fields were truncated'):
                self.prepare(p,[stage(z=.98,observe=True)])
        self.assertIsNone(p._compiled_plan);self.assertFalse(self.sent)

    def test_hold_obeys_the_same_cap_at_different_control_rates(self):
        from dataclasses import replace
        for hz in (10,25,50):
            p=self.policy();p.action_spec=replace(p.action_spec,control_hz=hz)
            p._max_duration_s=1.
            refused=p._handle_motion('hold',{'seconds':2.},self.observation)
            self.assertIsNone(refused.chunk);self.assertIn('continuous execution cap',refused.tool_result)
            accepted=p._handle_motion('hold',{'seconds':.5},self.observation)
            self.assertIsNotNone(accepted.chunk);self.assertLessEqual(len(accepted.chunk.actions),p._max_steps)


if __name__=='__main__':unittest.main()
