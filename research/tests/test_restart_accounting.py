"""A protocol restart retains costs and budgets, with clean native sessions."""
import hashlib
import json
from pathlib import Path
import unittest
import test_codex_cli as fixtures
from snowball.budget import CallBudget
from snowball.codex_cli import CodexCliClient
from snowball.native_usage import summarize_role
from snowball.runtime import retain_call_accounting,resolved_episode_contract,episode_memory_input


class RestartAccounting(unittest.TestCase):
    setUp=fixtures.CodexCliTests.setUp
    tearDown=fixtures.CodexCliTests.tearDown
    received=fixtures.CodexCliTests.received
    observation=fixtures.CodexCliTests.observation

    def history(self):
        p=CallBudget(self.root/'p.jsonl',3);m=CallBudget(self.root/'m.jsonl',3)
        self.client.budget=p
        self.client.complete([{'role':'user','content':'old privileged context - do not resume'}],self.tools)
        manager=CodexCliClient(self.client.root/'management',role='manager',executable=self.executable,budget=m)
        manager.complete([{'role':'user','content':'old management context'}],self.tools)
        source=self.client.root;names=[]
        for subdir in (Path('.'),Path('management')):
            names.append(subdir/'cli_calls.jsonl')
            for path in (source/subdir/'cli').glob('*/*'):
                if path.name in ('invocation.json','events.jsonl','native_rollout.jsonl'):names.append(path.relative_to(source))
        manifest=self.root/'history.json'
        manifest.write_text(json.dumps({'task':'press_by_number','layout':61,'source_run':str(source),
            'files':{str(name):hashlib.sha256((source/name).read_bytes()).hexdigest() for name in names},
            'meters':{'primary':summarize_role(source),'manager':summarize_role(source/'management')}}))
        protocol={'episode_accounting_history':{'17':{'path':str(manifest),'sha256':hashlib.sha256(manifest.read_bytes()).hexdigest()}}}
        return protocol,{'order':17,'task':'press_by_number','layout':61},{'primary':p,'manager':m}

    def test_costs_survive_but_no_old_session_or_messages_are_used(self):
        protocol,entry,budgets=self.history();destination=self.root/'new'
        retain_call_accounting(protocol,entry,destination,budgets)
        client=CodexCliClient(destination,executable=self.executable,budget=budgets['primary'])
        self.assertIsNone(client.session_id)
        self.assertEqual(client.summary()['cli_invocations'],1)
        client.complete([{'role':'user','content':'new public observation'}],self.tools)
        self.assertNotEqual(client.session_id,self.client.session_id)
        received=self.received(client)
        self.assertNotIn('resume',received['argv'])
        self.assertNotIn('old privileged context',json.dumps(received['prompt']))
        self.assertEqual(client.summary()['cli_invocations'],2)
        self.assertEqual(client.summary()['usage_reported']['input_tokens'],14)
        self.assertEqual(budgets['primary'].view()['used'],2)

    def test_accounting_requires_same_layout_and_same_cumulative_ledger(self):
        protocol,entry,budgets=self.history()
        with self.assertRaisesRegex(ValueError,'another task/layout'):
            retain_call_accounting(protocol,{**entry,'layout':7},self.root/'bad-layout',budgets)
        budgets['primary'].reserve('unaccounted','policy')
        with self.assertRaisesRegex(ValueError,'Cumulative allowance'):
            retain_call_accounting(protocol,entry,self.root/'bad-ledger',budgets)

    def test_approved_public_contract_is_hash_and_entry_bound(self):
        path=self.root/'answer.json';path.write_text(json.dumps({'answer':'Public operator clarification'}))
        row={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'task':'press_by_number','layout':61}
        protocol={'episode_contract_clarifications':{'17':row}}
        entry={'order':17,'task':'press_by_number','layout':61}
        self.assertEqual(resolved_episode_contract(protocol,entry)['data']['answer'],'Public operator clarification')
        with self.assertRaises(ValueError):resolved_episode_contract(protocol,{**entry,'layout':7})
        path.write_text('changed')
        with self.assertRaises(ValueError):resolved_episode_contract(protocol,entry)

    def test_checkpoint_and_monitor_keep_true_predecessor_chain(self):
        from experiment_monitor import check_episode_input
        source=self.root/'sealed.sqlite';source.write_bytes(b'sealed predecessor')
        checkpoint=self.root/'checkpoint.sqlite';checkpoint.write_bytes(b'authorized checkpoint')
        digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
        checkpoint.with_suffix('.manifest.json').write_text(json.dumps({'sha256':digest(checkpoint)}))
        row={'path':str(checkpoint),'sha256':digest(checkpoint),'predecessor_sha256':digest(source),
             'task':'press_by_number','layout':61}
        protocol={'episode_input_checkpoints':{'17':row}}
        entry={'order':17,'task':'press_by_number','layout':61,'input_memory':str(checkpoint)}
        self.assertEqual(episode_memory_input(protocol,entry,source),checkpoint)
        check_episode_input(protocol,str(source),entry,[])
        with self.assertRaises(ValueError):check_episode_input(protocol,str(source),{**entry,'input_memory':str(source)},[])
        with self.assertRaises(ValueError):episode_memory_input(protocol,{**entry,'layout':7},source)
        source.write_bytes(b'changed predecessor')
        with self.assertRaises(ValueError):episode_memory_input(protocol,entry,source)
