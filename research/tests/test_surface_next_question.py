"""A real surface readout has no top-level PASS; link the registered source instead."""
import json,unittest
from unittest.mock import patch
from archive_fixtures import require_robodojo

require_robodojo()

from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect.policy import MotionOutcome
from snowball.motion_core import MotionCore
from snowball.perception import select
from snowball.context import surface_readout
import test_cached_plans as f

class SurfaceNextQuestion(unittest.TestCase):
    setUp=f.CachedPlans.setUp
    tearDown=f.CachedPlans.tearDown
    policy=f.CachedPlans.policy
    capture=f.CachedPlans.capture
    def test_registered_readout_queues_question_without_global_status(self):
        p=self.policy();self.session.perception=select('rgbd_calibrated')
        raw={'samples':[{'label':'peg tip','status':'invalid','camera':'cam_head','sampled_pixel_uv':[1,1]}]}
        source=self.session.evidence('surface_inspection',{**raw,'before_observation_id':self.observation.extra['evidence_id']})
        packet={'evidence_id':source['id'],**surface_readout(raw,None)}
        self.assertNotIn('status',packet)
        with patch.object(MotionCore,'_handle_motion',return_value=MotionOutcome(chunk=None,tool_result=json.dumps(packet))) as base:
            p._handle_motion('inspect_surface',{'next_experience_question':'Which observation could resolve this invalid peg measurement?'},self.observation)
        self.assertNotIn('next_experience_question',base.call_args.args[1])
        self.assertEqual(self.session._auto_pending['question'],'Which observation could resolve this invalid peg measurement?')
        self.assertFalse(self.session._auto_pending['wait_for_motion'])
    def test_rejected_or_wrong_source_does_not_queue(self):
        p=self.policy();self.session.perception=select('rgbd_calibrated')
        for text in ['NEEDS_WORK: stale observation',json.dumps({'evidence_id':self.observation.extra['evidence_id'],'samples':[]})]:
            with patch.object(MotionCore,'_handle_motion',return_value=MotionOutcome(chunk=None,tool_result=text)):
                p._handle_motion('inspect_surface',{'next_experience_question':'Next decision?'},self.observation)
            self.assertIsNone(self.session._auto_pending)
if __name__=='__main__':unittest.main()
