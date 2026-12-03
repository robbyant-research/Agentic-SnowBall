"""Faults invalidate the unfinished stage and tail even with full command coverage."""
import json,unittest
from archive_fixtures import require_robodojo

require_robodojo()

from snowball import plans
import test_cached_plans as f
from test_stages import stage

class PlanTrackingFault(unittest.TestCase):
    setUp=f.CachedPlans.setUp
    tearDown=f.CachedPlans.tearDown
    policy=f.CachedPlans.policy
    capture=f.CachedPlans.capture
    native=f.CachedPlans.native
    prepare=f.CachedPlans.prepare
    execute=f.CachedPlans.execute

    def test_first_middle_and_last_faults_have_no_executable_tail(self):
        for position in range(3):
            for status in ('interrupted','unreached','unknown'):
                if position or status!='interrupted':self.tearDown();self.setUp()
                p=self.policy();preview=self.prepare(p,[stage(z=.96),stage(z=.97),stage(z=.98,observe=True)])
                rec=plans.admit(p,{'plan_id':preview['plan_id']},self.observation).plan
                count=[0]
                def fault(chunk,before):
                    result=self.native(chunk,before)
                    if count[0]==position:
                        data=dict(self.session.last_receipt['data']);data['tracking']={'status':status}
                        self.session.evidence('receipt',data)
                    count[0]+=1
                    return result
                final,stop=plans.execute(p,rec,self.observation,session=self.session,capture=lambda step,expose,**_:self.capture(step,expose),execute_chunk=fault,call_id='approval')
                self.assertFalse(stop);self.assertEqual(len(self.sent),position+1)
                self.assertTrue(p._requires_fresh_motion);self.assertIsNone(p._compiled_plan)
                returned=json.loads(p._messages[-1]['content'])
                self.assertEqual(returned['return_reason'],'body_tracking_'+status)
                self.assertIsNone(returned['next_execution_handle'])
                self.assertEqual(returned['remaining_stage_count'],3-position)
                with self.assertRaises(ValueError):plans.admit(p,{'plan_id':preview['plan_id']},final)
                self.assertIsNone(p._handle_motion('hold',{'seconds':.1},final).chunk)

if __name__=='__main__':unittest.main()
