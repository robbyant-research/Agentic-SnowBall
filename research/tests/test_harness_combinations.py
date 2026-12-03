"""Compiler invariants across supported profile/rate/arm/step/speed combinations."""
from dataclasses import replace
import itertools,unittest
import numpy as np
import test_cached_plans as f
import test_policy_pipeline as base
from test_stages import stage
from snowball.policy import EefAgentPolicy
from snowball.perception import select
from snowball import plans


class HarnessCombinations(unittest.TestCase):
    setUp=f.CachedPlans.setUp
    tearDown=f.CachedPlans.tearDown
    policy=f.CachedPlans.policy
    capture=f.CachedPlans.capture

    def test_supported_combination_invariants_without_claiming_physical_equivalence(self):
        original=self.spec
        for hz,profile,speed,both,budget in itertools.product((10,25,50),('rgb_only','rgbd_calibrated'),(.25,1.),(False,True),(.01,.1)):
            with self.subTest(hz=hz,profile=profile,speed=speed,both=both,budget=budget):
                self.spec=replace(original,control_hz=hz);seed=self.policy();self.session.perception=select(profile)
                p=EefAgentPolicy(action_spec=self.spec,env={'L4_INSPECT_DEPTH':'off'} if profile=='rgb_only' else {},client=base.Client([]),
                    planner=seed._planner,research=self.session,path_validator=lambda *_:{'status':'PASS'})
                p._arm_step_limits={arm:np.full(6,budget) for arm in ('left','right')}
                first=stage(z=.98,jaw=0,observe=True);second=stage(z=1.01,observe=True)
                if both:
                    for value in (first,second):
                        value['targets'].update({k.replace('left_','right_'):v if k!='left_x' else .3 for k,v in list(value['targets'].items())})
                first['speed_scale']=second['speed_scale']=speed
                preview=plans.prepare(p,{'stages':[first,second]},self.observation)
                self.assertEqual(len(preview['execution_windows']),2)
                last={a:np.asarray(self.observation.state[a+'_arm_joint_state']) for a in ('left','right')}
                for chunk in p._compiled_plan['chunks']:
                    self.assertEqual(chunk.control_hz,hz)
                    for action in chunk.actions:
                        for arm in ('left','right'):
                            now=np.asarray(action.data[arm+'_arm_joint_state'])
                            self.assertTrue(np.isfinite(now).all())
                            self.assertLessEqual(float(np.max(np.abs(now-last[arm]))),budget*speed+1e-6);last[arm]=now
                self.assertTrue(all(float(a.data['left_ee_joint_state'][0])==0 for a in p._compiled_plan['chunks'][1].actions))
                names={t['function']['name'] for t in p._tools}
                self.assertTrue({'plan_motion','execute_plan','inspect_rgb'}<=names)
                self.assertEqual('inspect_surface' in names,profile=='rgbd_calibrated')

    def test_inconsistent_depth_configuration_is_rejected_without_silent_profile_change(self):
        from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect.policy import InfrastructureFailure
        seed=self.policy()
        for profile,mode,error in [('rgb_only','surface_queries',InfrastructureFailure),('rgbd_calibrated','off',ValueError)]:
            self.session.perception=select(profile)
            with self.assertRaises(error):EefAgentPolicy(action_spec=self.spec,env={'L4_INSPECT_DEPTH':mode},
                client=base.Client([]),planner=seed._planner,research=self.session)

    def test_guided_history_cannot_silently_enter_free_choice_branch(self):
        from snowball.runtime import validate_history_lineage
        p=self.policy()
        validate_history_lineage(self.session.store, {})
        with self.assertRaises(ValueError):
            validate_history_lineage(self.session.store, {'development':{'actor_directive':'probe'}})
        guided={'validation_kind':'development_deployment','human_action_guidance':True,
            'development':{'actor_directive':'probe'}}
        validate_history_lineage(self.session.store, guided)
        self.session.evidence('development_operator_instruction',{'human_action_guidance':True})
        validate_history_lineage(self.session.store, guided)
        with self.assertRaisesRegex(ValueError, 'free-choice'):
            validate_history_lineage(self.session.store, {})


if __name__=='__main__':unittest.main()
