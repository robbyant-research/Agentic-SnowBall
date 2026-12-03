"""Counterfactual information/control tests; no hosted models or simulator."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from snowball.information import model_messages, model_view, source_view, text_available
from snowball.private_evaluation import MAKE_TOAST_PROCESS_SCORE, OFFICIAL_PROCESS_SCORE, PrivateEvaluation, process_score_mode
from snowball.trace import RunTrace


class InformationBoundaryTests(unittest.TestCase):
    def test_private_fields_vary_without_changing_public_input(self):
        def payload(label, count):
            return {'official_success':label,'remaining_steps':count,
                'nested':{'env_step':100-count,'physics_steps':count,
                    'execution':'partial','executed_actions':3,'planned_actions':8,
                    'physics_duration_s':0.12,'unknown_command':None},
                'call_budget':{'remaining':7},'measured_finger_joints_m':{'left':[0.01,0.01]}}
        self.assertEqual(model_view(payload(True,99)),model_view(payload(False,1)))
        result=model_view(payload(False,1))
        self.assertEqual(result['nested']['physics_duration_s'],0.12)
        self.assertEqual(result['call_budget']['remaining'],7)
        self.assertEqual(result['nested']['execution'],'partial')

    def test_raw_result_is_unavailable_but_sensor_and_execution_failures_survive(self):
        with self.assertRaises(ValueError):source_view('episode_result',{'official_success':True})
        self.assertEqual(source_view('receipt',{'execution':'outcome_unknown','failure_type':'CameraFailure'}),
                         {'execution':'outcome_unknown','failure_type':'CameraFailure'})

    def test_text_gate_distinguishes_privilege_from_uncertain_physical_claim(self):
        for value in ['env_step increased from 0 to 93','physics_step=22',
                      'native_episode_end','"official_success":true','Remaining steps: 700',
                      'Env steps remaining before the episode ends: 700']:
            self.assertFalse(text_available(value),value)
        self.assertTrue(text_available('Release supports rack occupancy, not official task success.'))
        self.assertTrue(text_available('The object slipped after rotation; force is unknown.'))

    def test_json_marker_and_nested_result_projection_is_idempotent(self):
        original=[{'role':'user','content':[{'type':'text','text':
            'State\n<SNOWBALL_CONTEXT>\n'+json.dumps({'remaining_steps':9,'manager_call_budget':{'remaining':4}})+'\n</SNOWBALL_CONTEXT>'},
            {'type':'text','text':'RGB_REFERENCE '+json.dumps({'env_step':3,'observation_id':'r:e1','camera':'head'})}]},
            {'role':'tool','content':json.dumps({'source_episode_results':[{'official_success':True}],
                'condition':'"official_success":true','execution':'complete'})}]
        projected=model_messages(original)
        self.assertNotIn('remaining_steps',json.dumps(projected))
        self.assertNotIn('official_success',json.dumps(projected))
        self.assertEqual(model_messages(projected),projected)
        self.assertIn('remaining_steps',json.dumps(original))

    def test_private_event_count_does_not_move_public_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace=RunTrace(Path(tmp)/'run',{})
            a=trace.event('observation',{})
            trace.event('first_native_terminal',{'official_success':True},visibility='private')
            trace.event('evaluation',{},visibility='private')
            b=trace.event('receipt',{})
            self.assertEqual((a['id'],b['id']),('run:e000001','run:e000002'))
            self.assertEqual(trace.sequence,2)

    def test_oracle_hit_or_failure_does_not_stop_control_or_render(self):
        for hit,alive in [(True,True),(False,False)]:
            calls=[];records=[]
            env=SimpleNamespace(num_envs=1,step_lim=5,take_action_cnt=[1],
                end_flag=[False],success=[alive])
            env.reward_manager=SimpleNamespace(get_reward=lambda **kwargs:calls.append(kwargs) or [float(hit)])
            trace=SimpleNamespace(event=lambda *args,**kwargs:records.append((args,kwargs)))
            evaluator=PrivateEvaluation(env,trace)
            self.assertFalse(env.is_episode_end())
            self.assertFalse(env.end_flag[0])
            self.assertEqual(evaluator.result()['official_success'],hit)
            env.take_action_cnt[0]=2
            self.assertFalse(env.is_episode_end())
            self.assertEqual(len(calls),1)
            self.assertEqual(len(records),1)
            env.take_action_cnt[0]=5
            self.assertTrue(env.is_episode_end())
            self.assertEqual(evaluator.result()['official_success'],hit)

    def test_first_horizon_failure_cannot_be_reversed_by_repeated_final_checks(self):
        calls=[]
        env=SimpleNamespace(num_envs=1,step_lim=2,take_action_cnt=[2],
            end_flag=[False],success=[True])
        env.reward_manager=SimpleNamespace(get_reward=lambda **kw:calls.append(kw) or [float(len(calls)>1)])
        evaluator=PrivateEvaluation(env,SimpleNamespace(event=lambda *args,**kwargs:None))
        self.assertTrue(env.is_episode_end())
        self.assertTrue(env.is_episode_end())
        self.assertEqual(calls,[{'final_check':True}])
        self.assertFalse(evaluator.result()['official_success'])

    def test_early_close_does_not_force_final_check_or_classify_native_failure(self):
        env=SimpleNamespace(num_envs=1,step_lim=5,take_action_cnt=[1],end_flag=[False],success=[True])
        calls=[]
        env.reward_manager=SimpleNamespace(get_reward=lambda **kw:calls.append(kw) or [0.])
        evaluator=PrivateEvaluation(env,SimpleNamespace(event=lambda *args,**kwargs:None))
        self.assertFalse(env.is_episode_end())
        self.assertIsNone(evaluator.result()['official_success'])
        self.assertEqual(calls,[{'final_check':False}])

    def test_default_official_score_mode_and_explicit_overrides(self):
        for task in ('make_toast', 'stack_bowls', 'push_T'):
            self.assertEqual(process_score_mode(task), OFFICIAL_PROCESS_SCORE)
            self.assertFalse(process_score_mode(task, False))
        self.assertEqual(process_score_mode('make_toast', MAKE_TOAST_PROCESS_SCORE), MAKE_TOAST_PROCESS_SCORE)
        with self.assertRaises(ValueError):
            process_score_mode('stack_bowls', MAKE_TOAST_PROCESS_SCORE)
        with self.assertRaises(ValueError):
            process_score_mode('stack_bowls', 'unknown-score-protocol')

    def test_official_partial_score_uses_the_executed_prefix(self):
        manager = SimpleNamespace(get_reward=Mock(return_value=[0.0]), get_score=Mock(return_value=[37.5]))
        env = SimpleNamespace(num_envs=1, step_lim=2, take_action_cnt=[1], end_flag=[False],
                              success=[True], reward_manager=manager, get_score=Mock())
        trace = Mock()
        evaluator = PrivateEvaluation(env, trace, process_score=process_score_mode('stack_bowls'))
        env.get_score.assert_called_once_with()
        self.assertFalse(env.is_episode_end())
        partial = evaluator.result()
        self.assertEqual(partial['process_score_100'], 37.5)
        self.assertEqual(partial['score_cut'], 'executed_prefix_end')
        self.assertIsNone(partial['official_success'])
        manager.get_reward.assert_called_once_with(final_check=False)
        self.assertEqual(model_view({'score': partial})['score'].get('process_score_100'), None)
        self.assertFalse(text_available('process_score_100=37.5'))
        trace.event.assert_not_called()

        env.take_action_cnt[0] = 2
        manager.get_score.return_value = [46.25]
        self.assertTrue(env.is_episode_end())
        manager.get_score.return_value = [99.0]
        self.assertEqual(evaluator.result()['process_score_100'], 46.25)
        self.assertEqual(evaluator.result()['score_cut'], 'first_native_terminal')
        self.assertEqual(trace.event.call_args.kwargs['visibility'], 'private')

    def test_official_binary_score_for_tasks_without_a_native_scorer(self):
        for reward, score in ((0.0, 0), (1.0, 100)):
            with self.subTest(reward=reward):
                manager = SimpleNamespace(get_reward=Mock(return_value=[reward]), get_score=Mock())
                env = SimpleNamespace(num_envs=1, step_lim=2, take_action_cnt=[2], end_flag=[False],
                                      success=[True], reward_manager=manager)
                evaluator = PrivateEvaluation(env, Mock(), process_score=process_score_mode('push_T'))
                self.assertTrue(env.is_episode_end())
                self.assertEqual(evaluator.result()['process_score_100'], score)
                manager.get_score.assert_not_called()

    def test_invalid_partial_score_is_reported_and_native_success_still_gets_full_credit(self):
        for reward in (0.0, 1.0):
            with self.subTest(reward=reward):
                manager = SimpleNamespace(get_reward=Mock(return_value=[reward]), get_score=Mock(return_value=[float('nan')]))
                env = SimpleNamespace(num_envs=1, step_lim=2, take_action_cnt=[2], end_flag=[False],
                                      success=[True], reward_manager=manager, get_score=Mock())
                evaluator = PrivateEvaluation(env, Mock(), process_score=process_score_mode('stack_bowls'))
                self.assertTrue(env.is_episode_end())
                result = evaluator.result()
                if reward:
                    self.assertEqual(result['process_score_100'], 100)
                else:
                    self.assertNotIn('process_score_100', result)
                    self.assertEqual(result['process_score_error'], 'unexpected_native_process_score')

    def test_legacy_success_label_prose_is_not_a_physical_knowledge_statement(self):
        from snowball.information import text_available,model_view
        text='Neither the public wording nor one successful whole-trace label distinguishes these rules.'
        self.assertFalse(text_available({'text':text,'conditions':{'scene':'toy'}}))
        self.assertNotIn('successful whole-trace label',json.dumps(model_view({'text':text})))
        self.assertFalse(text_available('The whole-episode success label was used.'))
        self.assertTrue(text_available('The observed lift does not establish official task success.'))
        self.assertTrue(text_available('Successful retention was visually observed after lifting.'))

    def test_reconstruction_counter_alias_cannot_reenter_source_or_chain_view(self):
        from snowball.information import source_view,model_view,text_available
        replay={'source_run':'source','source_endpoint':'source:e10','actual_observation':'new:e20',
                'env_actions':562,'model_calls':0,'attachment':'unknown_until_current_RGB_review'}
        delivered=source_view('prefix_replay_complete',replay)
        self.assertNotIn('env_actions',delivered)
        self.assertEqual(delivered['source_endpoint'],'source:e10')
        self.assertNotIn('env_actions',json.dumps(model_view({'summary':{'prefix_replay':replay}})))
        self.assertFalse(text_available('env_actions=562'))


if __name__=='__main__':unittest.main()
