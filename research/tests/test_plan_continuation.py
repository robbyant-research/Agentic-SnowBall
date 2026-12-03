"""Actor-approved checkpoint reuse, with no replay or inference at background captures."""
import copy,hashlib,json,unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import test_cached_plans as f
from test_stages import stage
from snowball import plans
from snowball.action_digest import digest
from snowball.experience.witness_attribution import BASIS, PROPOSAL_BASIS, attach_plan_declarations
from XPolicyLab.utils.process_data import encode_image_bit


class PlanContinuation(unittest.TestCase):
    setUp=f.CachedPlans.setUp
    tearDown=f.CachedPlans.tearDown
    policy=f.CachedPlans.policy
    capture=f.CachedPlans.capture
    native=f.CachedPlans.native
    prepare=f.CachedPlans.prepare
    execute=f.CachedPlans.execute

    def test_digest_preserves_only_explicit_valid_stage_speed_without_inventing_old_defaults(self):
        self.assertEqual(digest({'plan':{'stage_arguments':{'speed_scale':.25}}})['requested']['speed_scale'],.25)
        for plan in ({},{'stage_arguments':{}},{'stage_arguments':{'speed_scale':True}},
                {'stage_arguments':{'speed_scale':float('nan')}},{'stage_arguments':{'speed_scale':'x'*10000}}):
            summary=digest({'plan':plan},request={'speed_scale':.5})
            self.assertIsNone(summary['requested']['speed_scale'])
            self.assertEqual(summary['requested']['speed_scale_source'],'unknown_no_valid_explicit_stage_scale')
            self.assertLess(len(json.dumps(summary)),4096)

    def checkpoint(self):
        p=self.policy();preview=self.prepare(p,[stage(z=.97,observe=True),stage(z=.99,observe=True)])
        rec=plans.admit(p,{'plan_id':preview['plan_id']},self.observation).plan
        final,stop=self.execute(p,rec);self.assertFalse(stop)
        handle=json.loads(p._messages[-1]['content'])['next_execution_handle']
        self.assertTrue(handle);return p,final,handle,preview

    def delivered(self,p,observation):
        p._messages.append(p._observation_message(observation))
        p._calls+=1
        p._record_turn({},policy_step=observation.step,repair_attempt=0,latency_s=0.)

    def test_checkpoint_reuse_and_uninterrupted_plan_have_identical_native_command_stream(self):
        p,final,handle,preview=self.checkpoint();self.delivered(p,final)
        reused=plans.admit(p,{'plan_id':handle},final).plan;self.execute(p,reused)
        checkpoint_hashes=[plans.commands_hash(c.actions) for c in self.sent]
        self.tearDown();self.setUp();p=self.policy()
        preview=self.prepare(p,[stage(z=.97),stage(z=.99,observe=True)])
        rec=plans.admit(p,{'plan_id':preview['plan_id']},self.observation).plan;self.execute(p,rec)
        self.assertEqual(checkpoint_hashes,[plans.commands_hash(c.actions) for c in self.sent])
        self.assertEqual(len(self.starts),2)  # only initial compilation, never reuse replanning

    def test_witness_declarations_follow_the_proposal_and_only_one_approval(self):
        policy = self.policy()
        plain_tools = {item['function']['name']: item['function']['parameters']
                       for item in policy._build_tools(self.spec)}
        self.assertNotIn(BASIS, plain_tools['move_eef']['properties'])
        self.session.source_archive = SimpleNamespace()
        self.session.archive_attempt = 'first_native_call'
        declarations = {'move_eef': {'attribution': 'direct'}, 'plan_motion': {'attribution': 'proposal'},
                        'execute_plan': {'attribution': 'approval'}}
        basis = {'witness_id': 'stage', 'view': 'stage', 'observed': 'Visible condition.',
                 'changed_choice': True}
        def run_window(admission, observation):
            def execute_stage(chunk, before):
                return self.native(attach_plan_declarations(chunk, admission.chunk.plan), before)

            return plans.execute(policy, admission.chunk.plan, observation, session=self.session,
                                 capture=self.capture, execute_chunk=execute_stage, call_id='approval')

        with patch('snowball.experience.witness_attribution.record_attribution',
                   side_effect=lambda _, data, tool, *args, **kw: declarations[tool]):
            target = {'targets': {'left_gripper': .75}, 'note': 'Direct fixture.'}
            baseline = policy._handle_motion('move_eef', target, self.observation).chunk
            direct = policy._handle_motion('move_eef', {**target, BASIS: basis}, self.observation).chunk
            self.assertEqual(plans.commands_hash(direct.actions), plans.commands_hash(baseline.actions))
            self.assertEqual(direct.meta['execution_strategy'][BASIS], declarations['move_eef'])
            requests = {'stages': [stage(z=.97, observe=True), stage(z=.99, observe=True)], BASIS: basis}
            compiled = policy._handle_motion('plan_motion', requests, self.observation)
            plan_id = json.loads(compiled.tool_result)['plan_id']
            cached = policy._compiled_plan
            self.assertEqual(cached[PROPOSAL_BASIS], declarations['plan_motion'])
            approval = policy._handle_motion(
                'execute_plan', {'plan_id': plan_id, BASIS: basis}, self.observation,
            )
            final, stopped = run_window(approval, self.observation)
            self.assertFalse(stopped)
            handle = json.loads(policy._messages[-1]['content'])['next_execution_handle']
            self.assertTrue(handle)
            self.delivered(policy, final)
            continuation = policy._handle_motion('execute_plan', {'plan_id': handle}, final)
            run_window(continuation, final)
        self.assertEqual([plans.commands_hash(c.actions) for c in self.sent], cached['command_hashes'])
        first, tail = [c.meta['execution_strategy'] for c in self.sent]
        self.assertEqual(first[BASIS], declarations['execute_plan'])
        self.assertNotIn(BASIS, tail)
        self.assertEqual(first[PROPOSAL_BASIS], tail[PROPOSAL_BASIS])

    def test_delivery_precedes_approval_and_every_handle_is_single_use(self):
        p,final,handle,_=self.checkpoint()
        with self.assertRaisesRegex(ValueError,'Review the new actual observation'):plans.admit(p,{'plan_id':handle},final)
        self.assertEqual(p._compiled_plan['handle'],handle)
        self.delivered(p,final);rec=plans.admit(p,{'plan_id':handle},final).plan
        self.assertIsNone(p._compiled_plan)
        with self.assertRaises(ValueError):plans.admit(p,{'plan_id':handle},final)
        self.execute(p,rec);self.assertIsNone(p._compiled_plan)

    def test_schema_error_and_arrival_readout_do_not_destroy_valid_tail(self):
        p,final,handle,_=self.checkpoint();self.assertTrue(p._last_targets)
        self.delivered(p,final);self.assertFalse(p._last_targets)
        with self.assertRaises(ValueError):plans.admit(p,{'plan_id':handle,'typo':True},final)
        self.assertEqual(p._compiled_plan['handle'],handle)
        rec=plans.admit(p,{'plan_id':handle},final).plan;self.execute(p,rec)
        self.assertEqual(len(self.sent),2)

    def test_physical_control_dependency_and_owner_changes_reject_without_tail_motion(self):
        for change in ('jaw','confirmed','dependency','owner','short','new_plan'):
            if change!='jaw':self.tearDown();self.setUp()
            p,final,handle,_=self.checkpoint();self.delivered(p,final)
            if change=='jaw':p._gripper_goals['left']=.2
            elif change=='confirmed':p._last_executed_action['left_arm_joint_state'][0]+=.001
            elif change=='dependency':self.session.dependencies['planner']='changed'
            elif change=='owner':p._plan_owner_nonce='new_owner'
            elif change=='short':p._handle_motion('move_eef',{'targets':{'left_gripper':1},'note':'new actor choice'},final)
            else:self.prepare(p,[stage(z=.99,observe=True)])
            with self.assertRaises(ValueError):plans.admit(p,{'plan_id':handle},final)
            self.assertEqual(len(self.sent),1)

    def test_readonly_RGB_and_experience_queries_preserve_handle(self):
        p,final,handle,_=self.checkpoint()
        # A fresh same-epoch RGB observation is harmless; it must actually reach
        # the actor. The immutable tail remains bound to physical/control state.
        image=final.images['head'];raw=encode_image_bit(image,quality=95)
        path=Path(self.temp.name)/'checkpoint.jpg';path.write_bytes(raw)
        ref=self.session.evidence('observation',{**self.session.current_observation['data'],
            'images':{'head':{'path':str(path),'sha256':hashlib.sha256(raw).hexdigest()}}})
        final=replace(final,extra={'evidence_id':ref['id']});self.observation=self.live=final
        self.delivered(p,final)
        result=p._handle_motion('inspect_rgb',{'observation_id':ref['id'],'camera':'head'},final)
        self.assertIsNone(result.chunk);self.assertFalse(result.repairable)
        self.session.query_experience({'mode':'browse','level':'knowledge','domain':'external'})
        rec=plans.admit(p,{'plan_id':handle},final).plan;self.execute(p,rec)
        self.assertEqual(len(self.sent),2)

    def test_only_confirmed_opening_binding_transition_can_cross_an_in_window_join(self):
        for mutation in ('none','before','after','other_arm'):
            if mutation!='none':self.tearDown();self.setUp()
            p=self.policy();p._gripper_goals={'left':0.}
            self.live=replace(self.live,state={**self.live.state,'left_ee_joint_state':np.array([0.])})
            self.capture(0,True)
            self.session.attachment['left']={'tool':'mallet','state':'visually_supported','grip_region':'handle'}
            self.session.dependencies.update({'attachment:left':'old_left','attachment:right':'old_right'})
            a=stage(jaw=1.);a['targets']={'left_gripper':1.}
            preview=self.prepare(p,[a,stage(z=.99,observe=True)])
            rec=plans.admit(p,{'plan_id':preview['plan_id']},self.observation).plan
            def capture(step,expose):
                frame=self.capture(step,expose)
                if mutation=='before' and not self.sent:self.session.dependencies['attachment:left']='unexpected'
                return frame
            def execute(chunk,before):
                from types import SimpleNamespace
                from snowball.execution import execute_chunk
                self.sent.append(copy.deepcopy(chunk))
                env=SimpleNamespace(step_lim=999,take_action_cnt=[0],
                    sim=SimpleNamespace(sim=SimpleNamespace(current_time_step_index=0)),is_episode_end=lambda:False)
                def take_action(data):
                    state={**self.live.state,**data}
                    for arm in ('left','right'):state[arm+'_ee_pose']=p._planner.flange(arm,state[arm+'_arm_joint_state'])
                    self.live=replace(self.live,state=state)
                    env.take_action_cnt[0]+=1;env.sim.sim.current_time_step_index+=10
                env.take_action=take_action
                for arm in ('left','right'):
                    key=arm+'_ee_joint_state'
                    changes=np.diff([float(before.state[key][0])]+[float(a.data[key][0]) for a in chunk.actions])
                    self.assertTrue(np.all(changes>=0) or np.all(changes<=0))
                def sample(step):
                    ref=self.trace.event('execution_frame',{},visibility='recorded_not_exposed')
                    return replace(self.live,extra={'evidence_id':ref['id']})
                result=execute_chunk(env,chunk,trace=self.trace,session=self.session,capture=self.capture,
                    sample=sample,observation=before,call_id='production_binding_test')
                if len(self.sent)==1 and mutation in ('after','other_arm'):
                    self.session.dependencies['attachment:'+('right' if mutation=='other_arm' else 'left')]='unexpected'
                return result
            plans.execute(p,rec,self.observation,session=self.session,capture=capture,execute_chunk=execute,call_id='binding')
            packet=json.loads(p._messages[-1]['content'])
            self.assertEqual(len(self.sent),2 if mutation=='none' else 0 if mutation=='before' else 1)
            self.assertEqual(packet['return_reason'],'observation_boundary' if mutation=='none' else 'dependencies_changed')
            self.assertIsNone(packet['next_execution_handle'])
            if mutation=='none':self.assertEqual(self.session.attachment['left']['state'],'unknown')

    def test_visual_regrasp_interpretation_after_checkpoint_invalidates_old_tail(self):
        p,final,handle,_=self.checkpoint();self.delivered(p,final)
        p._handle_motion('query_experience',{'mode':'browse','level':'knowledge','domain':'external',
            'attachment_updates':[{'arm':'left','tool':'mallet','state':'visually_supported',
            'grip_region':'handle','binding_event':'regrasp','evidence':[final.extra['evidence_id']]}]},final)
        self.assertTrue(self.session.last_decisions[0]['accepted'])
        with self.assertRaises(ValueError):plans.admit(p,{'plan_id':handle},final)
        self.assertEqual(len(self.sent),1)

    def test_failed_boundary_capture_does_not_issue_a_handle(self):
        p=self.policy();preview=self.prepare(p,[stage(z=.97,observe=True),stage(z=.99,observe=True)])
        rec=plans.admit(p,{'plan_id':preview['plan_id']},self.observation).plan
        def failure(step,expose):
            if self.sent:raise RuntimeError('synthetic camera failure at checkpoint')
            return self.capture(step,expose)
        with self.assertRaises(RuntimeError):plans.execute(p,rec,self.observation,session=self.session,capture=failure,
            execute_chunk=self.native,call_id='one')
        self.assertIsNone(p._compiled_plan);self.assertEqual(len(self.sent),1)

    def test_partial_tail_is_not_parked_or_replayed(self):
        p,final,handle,_=self.checkpoint();self.delivered(p,final)
        rec=plans.admit(p,{'plan_id':handle},final).plan
        def partial(chunk,obs):
            self.native(chunk,obs);self.session.last_receipt['data']['execution']='partial';return 1,False
        plans.execute(p,rec,final,session=self.session,capture=self.capture,execute_chunk=partial,call_id='reuse')
        self.assertIsNone(p._compiled_plan)
        with self.assertRaises(ValueError):plans.admit(p,{'plan_id':handle},self.observation)
        self.assertIsNone(json.loads(p._messages[-1]['content'])['next_execution_handle'])

    def test_approval_provenance_uses_delivered_view_not_original_proposal(self):
        p,final,handle,preview=self.checkpoint();self.delivered(p,final)
        rec=plans.admit(p,{'plan_id':handle},final).plan;self.execute(p,rec)
        provenance=digest(self.session.last_receipt['data'])['decision_provenance']
        self.assertEqual(provenance['approval_source_observation_id'],final.extra['evidence_id'])
        self.assertNotEqual(provenance['proposal_source_observation_id'],provenance['approval_source_observation_id'])
        self.assertEqual(provenance['approval_delivery']['current_observation_id'],final.extra['evidence_id'])
        self.assertEqual(self.session.last_receipt['data']['plan']['approval_delivery']['views'][0]['observation_id'],final.extra['evidence_id'])

    def test_real_act_entry_reuses_tail_in_one_actor_call_after_reviewing_new_RGB(self):
        import test_policy_pipeline as native
        p=self.policy()
        class Client:
            count=0
            def complete(self,messages,tools):
                self.count+=1
                if self.count==1:call=native.call('plan_motion',{'stages':[stage(z=.97,observe=True),stage(z=.99,observe=True)]})
                elif self.count==2:call=native.call('execute_plan',{'plan_id':json.loads(messages[-1]['content'])['plan_id']})
                else:
                    result=next(json.loads(m['content']) for m in reversed(messages) if isinstance(m.get('content'),str) and 'next_execution_handle' in m['content'])
                    call=native.call('execute_plan',{'plan_id':result['next_execution_handle']})
                return {'choices':[{'message':{'role':'assistant','tool_calls':[call]},'finish_reason':'tool_calls'}]}
        p._client=Client();first=p.act(self.observation);self.assertIsInstance(first,plans.PlanExecution)
        final,_=self.execute(p,first.plan);self.assertEqual(p.calls,2)
        second=p.act(final);self.assertIsInstance(second,plans.PlanExecution)
        self.assertEqual(p.calls,3);self.assertEqual(len(self.starts),2)
        self.execute(p,second.plan);self.assertEqual(len(self.sent),2)

    def test_actual_transport_manifest_accumulates_inspection_views_and_separates_approval_attempt(self):
        from snowball.codex_cli import CodexCliClient
        p,final,handle,_=self.checkpoint()
        raw=encode_image_bit(final.images['head'],quality=95);path=Path(self.temp.name)/'actual.jpg';path.write_bytes(raw)
        ref=self.session.evidence('observation',{**self.session.current_observation['data'],
            'images':{'head':{'path':str(path),'sha256':hashlib.sha256(raw).hexdigest()}}})
        final=replace(final,extra={'evidence_id':ref['id']});self.observation=self.live=final
        transport=object.__new__(CodexCliClient);transport.role='policy';transport.session_id=None
        transport._submitted=0;transport._messages_ref=None;transport.workspace=Path(self.temp.name)/'wire'
        (transport.workspace/'images').mkdir(parents=True)
        def received(attempt):
            directory=Path(self.temp.name)/attempt;directory.mkdir()
            transport._input(p._messages,directory)
            content=(directory/'image_manifest.json').read_bytes()
            p._client.last_delivery={'native_attempt_id':attempt,'manifest_sha256':hashlib.sha256(content).hexdigest(),
                'views':[{k:v for k,v in row.items() if k!='path'} for row in json.loads(content)]}
            transport._messages_ref=p._messages;transport._submitted=len(p._messages)
            p._calls+=1;p._record_turn({},policy_step=final.step,repair_attempt=0,latency_s=0.)
        p._messages.append(p._observation_message(final));received('initial_A')
        inspected=p._handle_motion('inspect_rgb',{'observation_id':ref['id'],'camera':'head','roi':[1,1,7,7]},final)
        p._messages.append({'role':'tool','tool_call_id':'inspect_B','content':inspected.tool_result});received('inspection_B')
        p._messages.append({'role':'user','content':'Approve based on the delivered views'});received('approval_C')
        delivery=p._actor_observation_delivery
        self.assertEqual(delivery['approval_native_attempt_id'],'approval_C')
        self.assertEqual(delivery['first_current_view_delivery']['native_attempt_id'],'initial_A')
        self.assertEqual({v['delivered_in']['native_attempt_id'] for v in delivery['views']},{'initial_A','inspection_B'})
        self.assertEqual({v['view_kind'] for v in delivery['views']},{'full','crop','thumbnail'})
        self.assertTrue(all(v['observation_id']==ref['id'] for v in delivery['views']))
        rec=plans.admit(p,{'plan_id':handle},final).plan;self.execute(p,rec)
        self.assertEqual(self.session.last_receipt['data']['plan']['approval_delivery']['approval_native_attempt_id'],'approval_C')

    def test_historical_only_transport_images_cannot_mark_checkpoint_observation_delivered(self):
        p,final,handle,_=self.checkpoint();p._messages.append(p._observation_message(final))
        p._client.last_delivery={'native_attempt_id':'historical','manifest_sha256':'manifest',
            'views':[{'observation_id':'earlier_observation','camera':'head','sha256':'historical_jpeg',
                'temporal_role':'local_rgb_evidence'}]}
        p._calls+=1;p._record_turn({},policy_step=final.step,repair_attempt=0,latency_s=0.)
        self.assertFalse(p._compiled_plan['delivered']);self.assertFalse(p._actor_observation_delivery['views'])
        self.assertEqual(len(p._actor_observation_delivery['historical_views']),1)
        with self.assertRaisesRegex(ValueError,'Review the new actual observation'):plans.admit(p,{'plan_id':handle},final)

    def test_checkpoint_and_in_window_join_apply_the_same_numeric_deviation_limit(self):
        cases=[(0.,.02),(.005,.02),(.015,.02),(.005,.004)]
        first_case=True
        for bias,tolerance in cases:
            verdict=[]
            for checkpoint in (False,True):
                if not first_case:self.tearDown();self.setUp()
                first_case=False;p=self.policy();p._arm_step_limits={a:np.full(6,.01) for a in ('left','right')}
                a=stage(z=.97,observe=checkpoint);a['max_position_error_m']=tolerance
                preview=self.prepare(p,[a,stage(z=.99,observe=True)])
                rec=plans.admit(p,{'plan_id':preview['plan_id']},self.observation).plan
                def measured_deviation(chunk,obs):
                    result=self.native(chunk,obs)
                    if len(self.sent)==1:
                        q=np.asarray(self.live.state['left_arm_joint_state']).copy();q[0]+=bias
                        self.live=replace(self.live,state={**self.live.state,'left_arm_joint_state':q,
                            'left_ee_pose':p._planner.flange('left',q)})
                    return result
                plans.execute(p,rec,self.observation,session=self.session,capture=self.capture,
                    execute_chunk=measured_deviation,call_id='numeric_parity')
                packet=json.loads(p._messages[-1]['content'])
                verdict.append(bool(packet['next_execution_handle']) if checkpoint else len(self.sent)==2)
            self.assertEqual(verdict[0],verdict[1],(bias,tolerance,verdict))
            self.assertEqual(verdict[0],bias<=.01 and bias<=tolerance)

    def test_many_delivered_views_do_not_expand_ordinary_receipt_readout(self):
        delivery={'observation_id':'current','views':[{'observation_id':'current','camera':'head',
            'sha256':str(i)*64,'roi_xyxy':[i,0,i+1,1]} for i in range(1000)],'historical_views':[]}
        receipt={'plan':{'approval_delivery':copy.deepcopy(delivery)}}
        result=digest(receipt)
        self.assertLess(len(json.dumps(result).encode()),4096)
        self.assertEqual(result['decision_provenance']['approval_delivery']['current_view_count'],1000)
        self.assertEqual(receipt['plan']['approval_delivery'],delivery)


if __name__=='__main__':unittest.main()
