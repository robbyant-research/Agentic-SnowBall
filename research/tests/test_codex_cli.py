"""Subprocess-boundary tests with a local fake; no real model/auth/network."""
import base64
from contextlib import chdir
import json
import os
import tempfile
import unittest
from pathlib import Path
from snowball.codex_cli import CodexCliClient,CodexCliFailure,PrimaryCapacityAtAllowanceBoundary
from snowball.budget import CallBudget,BudgetExhausted

FAKE=r'''#!/usr/bin/env python3
import sys,json,os,time,uuid
from pathlib import Path
if '--version' in sys.argv:print('synthetic-codex');raise SystemExit
args=sys.argv[1:];out=Path(args[args.index('--output-last-message')+1]);workspace=Path(args[args.index('-C')+1])
os.chdir(workspace)
raw_prompt=sys.stdin.read()
prompt=json.loads(raw_prompt)
sid=args[args.index('resume')+1] if 'resume' in args else str(uuid.uuid4())
state=workspace/(sid+'.json')
prior=json.loads(state.read_text()) if state.exists() else {}
config=next(v for v in args if v.startswith('model_instructions_file='))
instructions=Path(json.loads(config.split('=',1)[1])).read_text()
tools=[{'function':f} for f in json.loads(instructions.split('AVAILABLE HOST TOOLS (name, description, complete parameter schema):\n')[1])]
turn=prior.get('turn',0)+1
state.write_text(json.dumps({'tools':tools,'turn':turn,'reported':prior.get('reported',0)}))
out.with_name('received.json').write_text(json.dumps({'prompt':prompt,'argv':args,
 'instructions':instructions,'parent_payload_inherited':'CODEX_REMOTE_PAYLOAD' in os.environ}))
print(json.dumps({'type':'thread.started','thread_id':sid}),flush=True)
if os.environ.get('SNOWBALL_FAKE_MODE')=='timeout':time.sleep(10)
if os.environ.get('SNOWBALL_FAKE_MODE') in ('capacity','interrupted','malformed_failure'):
 print(json.dumps({'type':'turn.started'}),flush=True)
 print(json.dumps({'type':'error','message':'Selected model is at capacity. Please try a different model.'}),flush=True)
 if os.environ['SNOWBALL_FAKE_MODE']!='interrupted':
  print(json.dumps({'type':'turn.failed','error':{'message':'Selected model is at capacity. Please try a different model.'}}),flush=True)
 if os.environ['SNOWBALL_FAKE_MODE']=='malformed_failure':print('{interrupted',flush=True)
 raise SystemExit(1)
name='give_up' if os.environ.get('SNOWBALL_FAKE_MODE')=='obsolete_stop' else tools[0]['function']['name']
result={'tool':name,'arguments_json':json.dumps({'targets':{'left_z':.9},'note':'Synthetic'} if name=='move_eef' else {})}
out.write_text(json.dumps(result))
reported=prior.get('reported',0)+1
state.write_text(json.dumps({'tools':tools,'turn':turn,'reported':reported}))
turn_id=str(uuid.uuid4());model=args[args.index('-m')+1]
effort=json.loads(next(v.split('=',1)[1] for v in args if v.startswith('model_reasoning_effort=')))
native=Path(os.environ['CODEX_HOME'])/'sessions'/'2026'/'10'/'27'/('rollout-'+sid+'.jsonl')
native.parent.mkdir(parents=True,exist_ok=True)
usage={'input_tokens':7,'cached_input_tokens':2,'cache_write_input_tokens':0,'output_tokens':9,'reasoning_output_tokens':3}
total={k:v*reported for k,v in usage.items()}
with native.open('a') as stream:
 if reported==1:stream.write(json.dumps({'type':'session_meta','payload':{'id':sid}})+'\n')
 if os.environ.get('SNOWBALL_FAKE_MODE')=='compact':
  stream.write(json.dumps({'type':'compacted','payload':{'compaction_response_id':'new-window'}})+'\n')
 stream.write(json.dumps({'type':'response_item','payload':{'type':'message','role':'user',
  'content':[{'type':'input_text','text':raw_prompt}]}})+'\n')
 stream.write(json.dumps({'type':'event_msg','payload':{'type':'token_count',
  'info':{'model_context_window':200000,'last_token_usage':{'total_tokens':1000}}}})+'\n')
 stream.write(json.dumps({'type':'turn_context','payload':{'turn_id':turn_id,'model':model,'effort':effort}})+'\n')
 stream.write(json.dumps({'type':'token_usage_record','payload':{'session_id':sid,'thread_id':sid,'turn_id':turn_id,'root_turn_id':turn_id,'response_id':str(uuid.uuid4()),'usage':usage,'thread_token_usage':total}})+'\n')
if os.environ.get('SNOWBALL_FAKE_MODE')=='tool':print(json.dumps({'type':'item.completed','item':{'type':'command_execution'}}),flush=True)
print(json.dumps({'type':'turn.completed','usage':{'input_tokens':7*reported,'output_tokens':9*reported}}),flush=True)
'''

class CodexCliTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch
        pacing=patch('snowball.native_dispatch.MIN_START_INTERVAL_SECONDS',.001)
        pacing.start();self.addCleanup(pacing.stop)
        stop=patch.object(CodexCliClient,'_capacity_resume',return_value=False)
        stop.start();self.addCleanup(stop.stop)
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        env=patch.dict(os.environ,{'CODEX_HOME':str(self.root/'codex-home')});env.start();self.addCleanup(env.stop)
        executable=self.root/'fake-codex';executable.write_text(FAKE);executable.chmod(0o700)
        self.executable=str(executable);self.client=CodexCliClient(self.root/'run',executable=self.executable,timeout=3)
        self.tools=[{'function':{'name':'move_eef','parameters':{}}}]
    def tearDown(self):os.environ.pop('SNOWBALL_FAKE_MODE',None);os.environ.pop('CODEX_REMOTE_PAYLOAD',None);self.temp.cleanup()
    def received(self,client=None):
        client=client or self.client
        return json.loads((client.root/'cli'/client.last_attempt_id/'received.json').read_text())
    def observation(self,n):
        uri='data:image/jpeg;base64,'+base64.b64encode(f'image{n}'.encode()).decode()
        return {'role':'user','content':[{'type':'text','text':f'state{n}'},
            {'type':'text','text':'RGB_REFERENCE '+json.dumps({'observation_id':f'obs{n}','camera':'head','temporal_role':'new_observation'})},
            {'type':'image_url','image_url':{'url':uri}}]}

    def test_relative_run_path_survives_native_workspace_change(self):
        path = self.root / 'relative_run'
        with chdir(self.root):
            client = CodexCliClient(Path('relative_run'), executable=self.executable, timeout=3)
            client.complete([self.observation(0)], self.tools)
        self.assertTrue(client.root.is_absolute())
        self.assertEqual(client.root.resolve(), path.resolve())
        attempt = path / 'cli' / client.last_attempt_id
        images = json.loads((attempt / 'input' / 'image_manifest.json').read_text())
        self.assertEqual([image['observation_id'] for image in images], ['obs0'])
        self.assertTrue((attempt / 'final.json').is_file())
        self.assertEqual(client.summary()['completed_turns'], 1)

    def test_exact_repeat_is_replaced_in_the_native_prompt_and_audited(self):
        full={'source':'planning_no_path','question_instance':1,
              'answer':{'records':[{'id':'k1','statement_complete':True,'text':'Witnessed conditions.'}]}}
        pointer={'source':'planning_no_path','question_instance':2,
                 'answer':{'records':[],'navigation':[{'id':'k1','revision':1}]}}
        messages=[self.observation(0)]
        def set_readout(packet):
            messages[0]['content'][0]['text']='state\n<SNOWBALL_CONTEXT>\n'+json.dumps({
                'current_observation_id':'obs0','automatic_experience':packet})+'\n</SNOWBALL_CONTEXT>'
        set_readout(full)
        self.client.complete(messages,self.tools)
        prior=self.client.last_delivery
        self.assertIn('automatic_statement_in_context',prior)
        full={**full,'question_instance':2}
        set_readout(full)
        audit={'prior_input_sha256':prior['input_sha256'],'native_context_window':prior['automatic_context_window']}
        self.client.set_automatic_repeat({'full':full,'pointer':pointer,'audit':audit,'delivery':prior})
        self.client.complete(messages,self.tools)
        d=self.client.last_delivery
        self.assertEqual(self.received()['prompt']['current_readout']['automatic_experience'],pointer)
        self.assertTrue(d['automatic_experience_repeat']['prior_input_still_in_native_window'])
        self.assertEqual(d['automatic_statement_in_context'],prior['input_sha256'])
        self.client.set_automatic_repeat({'full':full,'pointer':pointer,'audit':audit,'delivery':d})
        os.environ['SNOWBALL_FAKE_MODE']='compact'
        self.client.complete(messages,self.tools)
        self.assertFalse(self.client.last_delivery['automatic_experience_repeat']['prior_input_still_in_native_window'])
    def test_resume_same_sid_only_appends_new_images_and_host_results(self):
        messages=[{'role':'system','content':'action contract'},self.observation(0)]
        response=self.client.complete(messages,self.tools);sid=self.client.session_id
        messages.extend([response['choices'][0]['message'],{'role':'tool','tool_call_id':self.client.last_attempt_id,'content':'actual receipt'},self.observation(1)])
        self.client.complete(messages,self.tools)
        received=self.received();serialized=json.dumps(received['prompt'])
        self.assertEqual(self.client.session_id,sid);self.assertIn('resume',received['argv'])
        self.assertNotIn('robot_tools',received['prompt']);self.assertNotIn('state0',serialized)
        self.assertIn('actual receipt',serialized);self.assertIn('state1',serialized)
        self.assertFalse(any(m['role']=='assistant' for m in received['prompt']['conversation']))
        manifest=json.loads((self.client.root/'cli'/self.client.last_attempt_id/'input/image_manifest.json').read_text())
        self.assertEqual({r['observation_id'] for r in manifest},{'obs1'})
        self.assertEqual(self.client.last_delivery['native_attempt_id'],self.client.last_attempt_id)
        self.assertEqual({r['observation_id'] for r in self.client.last_delivery['views']},{'obs1'})
        self.assertTrue(all('path' not in r for r in self.client.last_delivery['views']))
        self.assertEqual(self.client.summary()['cli_invocations'],2)
        self.assertEqual(self.client.summary()['usage_reported'],{'input_tokens':14,'cached_input_tokens':4,'cache_write_input_tokens':0,'output_tokens':18,'reasoning_output_tokens':6})
        self.assertFalse(any(arg.startswith('model_auto_compact_token_limit=') for arg in received['argv']))
        invocation = json.loads((self.client.root/'cli'/self.client.last_attempt_id/'invocation.json').read_text())
        self.assertIsNone(invocation['requested_service_tier'])
        self.assertFalse(any(arg.startswith('service_tier=') for arg in received['argv']))

    def test_decision_question_delivery_requires_the_actual_native_context(self):
        question = {'id':'dq_fixture','check':'Observe the support change'}
        navigation = {'id':question['id'],'when':'Before withdrawing support'}
        self.client.knowledge_provider=lambda: {'decision_question':navigation}
        messages=[self.observation(0)]
        self.client.complete(messages,self.tools)
        self.assertEqual(self.client.last_delivery['decision_question_navigation'],question['id'])
        self.assertNotIn('decision_question_retained',self.client.last_delivery)
        messages.append({'role':'tool','content':json.dumps({'decision_question':question})})
        self.client.complete(messages,self.tools)
        self.assertEqual(self.client.last_delivery['decision_question_input']['id'],question['id'])
        self.assertTrue(self.client.last_delivery['decision_question_retained'])
        self.client.complete(messages,self.tools)
        self.assertNotIn('decision_question_input',self.client.last_delivery)
        self.assertTrue(self.client.last_delivery['decision_question_retained'])
        os.environ['SNOWBALL_FAKE_MODE']='compact'
        self.client.complete(messages,self.tools)
        self.assertFalse(self.client.last_delivery['decision_question_retained'])

    def test_derived_preview_is_neither_current_observation_nor_historical_witness(self):
        import hashlib
        raw=b'preview';digest=hashlib.sha256(raw).hexdigest()
        reference={'temporal_role':'robot_plan_preview','observation_id':'source_obs','camera':'head',
            'sha256':digest,'source_RGB_sha256':'original_rgb','plan_id':'proposed_plan',
            'public_geometry_sha256':{'urdf':'pinned_public_geometry'}}
        message={'role':'tool','tool_call_id':'preview','content':[
            {'type':'text','text':'RGB_REFERENCE '+json.dumps(reference)},
            {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(raw).decode()}}]}
        self.client.complete([message],self.tools)
        manifest=json.loads((self.client.root/'cli'/self.client.last_attempt_id/'input/image_manifest.json').read_text())
        self.assertEqual(manifest[0]['temporal_role'],'robot_plan_preview')
        for invalid in ({**message,'role':'user'}, {**message,'content':[
                {'type':'text','text':'RGB_REFERENCE '+json.dumps({**reference,'public_geometry_sha256':{}})},message['content'][1]]}):
            directory=self.root/('bad-'+str(len(list(self.root.glob('bad-*')))));directory.mkdir()
            with self.assertRaises(CodexCliFailure):self.client._input([invalid],directory)
    def test_tools_change_and_terminal_new_input_keep_episode_sid(self):
        self.client.complete([self.observation(0)],self.tools);sid=self.client.session_id
        self.client.complete([{'role':'user','content':'Terminal review'}],[{'function':{'name':'finish_review','parameters':{}}}])
        received=self.received();self.assertEqual(self.client.session_id,sid)
        self.assertNotIn('robot_tools',received['prompt'])
        self.assertIn('finish_review',received['instructions'])
    def test_manager_one_sid_per_transaction_and_chosen_model(self):
        client=CodexCliClient(self.root/'management',role='manager',executable=self.executable)
        tools=[{'function':{'name':'publish_materials','parameters':{}}}]
        client.start_transaction();client.complete([{'role':'user','content':'request one'}],tools);sid=client.session_id
        client.start_transaction();client.complete([{'role':'user','content':'request two'}],tools)
        self.assertNotEqual(sid,client.session_id)
        invocation=json.loads((client.root/'cli'/client.last_attempt_id/'invocation.json').read_text())
        self.assertEqual(invocation['model'],'gpt-6.1-sol');self.assertEqual(invocation['effort'],'xhigh')
        self.assertEqual(invocation['requested_service_tier'], 'fast')
        self.assertIn('service_tier="fast"', self.received(client)['argv'])
        self.assertEqual(client.summary()['usage_reported'],{'input_tokens':14,'cached_input_tokens':4,'cache_write_input_tokens':0,'output_tokens':18,'reasoning_output_tokens':6})

    def test_explicit_standard_is_used_for_each_role(self):
        for role in ('policy', 'manager'):
            with self.subTest(role=role):
                client = CodexCliClient(self.root / role, executable=self.executable,
                                        role=role, service_tier='default')
                client.complete([{'role': 'user', 'content': 'Request'}], self.tools)
                argv = self.received(client)['argv']
                invocation = json.loads((client.root / 'cli' / client.last_attempt_id / 'invocation.json').read_text())
                self.assertEqual(invocation['requested_service_tier'], 'default')
                self.assertIn('service_tier="default"', argv)
                self.assertIn('features.fast_mode=false', argv)
    def test_unexpected_native_tool_rejected_without_action_or_retry(self):
        os.environ['SNOWBALL_FAKE_MODE']='tool'
        with self.assertRaises(CodexCliFailure):self.client.complete([self.observation(0)],self.tools)
        with self.assertRaises(CodexCliFailure):self.client.complete([self.observation(0)],self.tools)
        self.assertEqual(self.client.summary()['cli_invocations'],1)
    def test_completed_obsolete_stop_reaches_only_policy_denial_handler(self):
        os.environ['SNOWBALL_FAKE_MODE']='obsolete_stop'
        result=self.client.complete([self.observation(0)],self.tools)
        self.assertEqual(result['choices'][0]['message']['tool_calls'][0]['function']['name'],'give_up')
        self.assertNotIn('give_up',self.received()['instructions'])
        manager=CodexCliClient(self.root/'manager',role='manager',executable=self.executable,timeout=3)
        with self.assertRaises(CodexCliFailure):
            manager.complete([self.observation(0)],self.tools)
    def test_unknown_is_not_retried_or_refunded(self):
        budget=CallBudget(self.root/'allowance.jsonl',2);self.client.budget=budget;self.client.timeout=.2
        os.environ['SNOWBALL_FAKE_MODE']='timeout'
        with self.assertRaises(CodexCliFailure):self.client.complete([self.observation(0)],self.tools)
        self.assertEqual(budget.view()['used'],1);self.assertEqual(self.client.summary()['outcome_unknown'],1)
        with self.assertRaises(CodexCliFailure):self.client.complete([self.observation(0)],self.tools)
        self.assertEqual(budget.view()['used'],1)

    def test_explicit_failed_turn_is_charged_but_not_unknown_or_accepted(self):
        budget=CallBudget(self.root/'allowance.jsonl',2);self.client.budget=budget
        os.environ['SNOWBALL_FAKE_MODE']='capacity'
        with self.assertRaises(CodexCliFailure):self.client.complete([self.observation(0)],self.tools)
        summary=self.client.summary()
        self.assertEqual((summary['cli_invocations'],summary['completed_turns'],
            summary['structured_responses_accepted'],summary['outcome_unknown'],
            summary['native_failed_turns']),(1,0,0,0,1))
        self.assertEqual(summary['usage_reported'],{})
        with self.assertRaises(CodexCliFailure):self.client.complete([self.observation(0)],self.tools)
        self.assertEqual(budget.view()['used'],1)

    def test_error_without_terminal_failure_remains_unknown(self):
        self.client.budget=CallBudget(self.root/'last-allowance.jsonl',1)
        os.environ['SNOWBALL_FAKE_MODE']='interrupted'
        with self.assertRaises(CodexCliFailure) as failure:self.client.complete([self.observation(0)],self.tools)
        self.assertNotIsInstance(failure.exception,PrimaryCapacityAtAllowanceBoundary)
        self.assertEqual(self.client.summary()['outcome_unknown'],1)
        self.assertEqual(self.client.summary()['native_failed_turns'],0)

    def test_final_explicit_capacity_failure_closes_the_exhausted_primary_allowance(self):
        budget=CallBudget(self.root/'last-allowance.jsonl',2);self.client.budget=budget
        self.client.complete([self.observation(0)],self.tools)
        os.environ['SNOWBALL_FAKE_MODE']='capacity'
        with self.assertRaises(PrimaryCapacityAtAllowanceBoundary):
            self.client.complete([self.observation(1)],self.tools)
        self.assertEqual(budget.view()['used'],2)
        summary=self.client.summary()
        self.assertEqual(summary['native_failed_turns'],1)
        self.assertEqual(summary['outcome_unknown'],0)
        self.assertFalse((self.client.root/'CAPACITY_WAIT.json').exists())

    def test_malformed_failure_trace_is_not_promoted_to_known_failure(self):
        os.environ['SNOWBALL_FAKE_MODE']='malformed_failure'
        with self.assertRaises(CodexCliFailure):self.client.complete([self.observation(0)],self.tools)
        self.assertEqual(self.client.summary()['outcome_unknown'],1)
        self.assertEqual(self.client.summary()['native_failed_turns'],0)
    def test_shared_persistent_budget_includes_both_roles_and_survives_restart(self):
        budget=CallBudget(self.root/'allowance.jsonl',2);self.client.budget=budget
        manager=CodexCliClient(self.root/'manager',role='manager',executable=self.executable,budget=budget)
        self.client.complete([self.observation(0)],self.tools)
        manager.complete([{'role':'user','content':'management'}],[{'function':{'name':'publish_materials','parameters':{}}}])
        restarted=CallBudget(budget.path,2);self.assertEqual(restarted.view()['remaining'],0)
        with self.assertRaises(BudgetExhausted):self.client.complete([self.observation(1)],self.tools)
        self.assertEqual(self.client.summary()['cli_invocations'],1)
        with self.assertRaises(ValueError):CallBudget(budget.path,3)
    def test_manager_accounting_does_not_consume_primary_only_allowance(self):
        budget=CallBudget(self.root/'primary.jsonl',1);self.client.budget=budget
        manager=CodexCliClient(self.root/'manager',role='manager',executable=self.executable)
        self.client.complete([self.observation(0)],self.tools)
        manager.complete([{'role':'user','content':'management'}],[{'function':{'name':'publish_materials','parameters':{}}}])
        self.assertEqual(budget.view()['used'],1);self.assertEqual(budget.view()['roles_recorded'],['policy'])
        self.assertEqual(manager.summary()['cli_invocations'],1)
        with self.assertRaises(BudgetExhausted):self.client.complete([self.observation(1)],self.tools)
    def test_parent_auth_payload_not_inherited_and_context_not_duplicated(self):
        os.environ['CODEX_REMOTE_PAYLOAD']='private_parent_payload'
        message=self.observation(0);message['content'][0]['text']+='\n<SNOWBALL_CONTEXT>\n'+json.dumps({'current_observation_id':'obs0'})+'\n</SNOWBALL_CONTEXT>'
        self.client.complete([message],self.tools)
        received=self.received();self.assertFalse(received['parent_payload_inherited'])
        self.assertNotIn('<SNOWBALL_CONTEXT>',json.dumps(received['prompt']['conversation']))
        self.assertEqual(received['prompt']['current_readout']['current_observation_id'],'obs0')

    def test_stable_contract_and_active_knowledge_are_resident_not_repeated_user_text(self):
        import hashlib
        self.client.knowledge_provider=lambda:{'knowledge':[{'id':'k1','text':'Current scoped relation'}]}
        messages=[{'role':'system','content':'Permanent action contract'},self.observation(0)]
        self.client.complete(messages,self.tools)
        self.client.complete([{'role':'user','content':'Next result'}],self.tools)
        directory=self.client.root/'cli'/self.client.last_attempt_id
        instructions=(directory/'input/instructions.txt').read_text()
        self.assertIn('Permanent action contract',instructions)
        self.assertIn('Current scoped relation',instructions)
        self.assertNotIn('Permanent action contract',json.dumps(self.received()['prompt']))
        preparation=json.loads((directory/'input/preparation.json').read_text())
        encoded=json.dumps(preparation,ensure_ascii=False)
        metrics=json.loads((directory/'input/context_metrics.json').read_text())
        self.assertEqual(metrics['preparation_sha256'],hashlib.sha256(encoded.encode()).hexdigest())
        actual=instructions.split('CURRENT STABLE PREPARATION (not current physical state):\n',1)[1].split('\nAVAILABLE HOST TOOLS',1)[0]
        self.assertEqual(actual,encoded)
        self.assertNotIn('delivery_manifest',instructions)
