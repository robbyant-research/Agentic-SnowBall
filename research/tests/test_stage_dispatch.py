"""Legacy live-replanned stages must not remain a second actor execution API."""
import unittest
import test_policy_pipeline as fixtures
import test_stages as staging
from test_stages import stage

class StageDispatch(unittest.TestCase):
    setUp=fixtures.PolicyPipelineTests.setUp
    tearDown=fixtures.PolicyPipelineTests.tearDown
    policy=staging.Stages.policy

    def test_legacy_entry_cannot_execute_unreviewed_stages(self):
        p=self.policy();out=p._handle_motion('move_eef_stages',{'stages':[stage()]},self.observation)
        self.assertIsNone(out.chunk);self.assertTrue(out.repairable);self.assertFalse(self.starts)
        self.assertIn('plan_motion',out.tool_result)

    def test_legacy_entry_absent_even_when_calibration_exists(self):
        p=self.policy();names={t['function']['name'] for t in p._build_tools(self.spec)}
        self.assertNotIn('move_eef_stages',names)
        self.assertTrue({'plan_motion','execute_plan'}<=names)

    def test_legacy_preview_does_not_call_old_target_overlay(self):
        p=self.policy();called=[];p.preview_renderer=lambda *_:called.append(True)
        out=p._handle_motion('move_eef_stages',{'stages':[stage()],'preview':True},self.observation)
        self.assertIsNone(out.chunk);self.assertFalse(called);self.assertFalse(self.starts)

if __name__=='__main__':unittest.main()
