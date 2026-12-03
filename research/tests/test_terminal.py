"""Terminal authority and restoration checks; no real model or simulator."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from snowball.memory import MemoryStore
from snowball.session import MemorySession
from snowball.terminal import restore_session, archive
from snowball.trace import RunTrace, write_once
from manager_fixtures import ScriptedManager, response


class Policy:
    def __init__(self, turns):
        self.turns = iter(turns)
        self.inputs = []
        self.last_attempt_id = 'offline_policy'
        self.session_id = None
        self.budget = None

    def complete(self, messages, tools):
        self.inputs.append((copy.deepcopy(messages), copy.deepcopy(tools)))
        return response(*next(self.turns))


class TerminalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.store = MemoryStore(root / 'memory.sqlite')
        self.trace = RunTrace(root / 'episode', {'task': 'arbitrary_task', 'prefix_replay': None,
            'perception_profile': 'rgbd_calibrated'})
        self.session = MemorySession(self.trace, self.store, task='arbitrary_task', dependencies={'body': 'body1'})
        self.session.evidence('known_config', {'action_spec': 'static config'})
        self.session.task_specification = self.session.evidence('task_specification', {'instruction': 'original full task'})
        self.session.task_instruction = 'original full task'
        raw = b'offline_pixels'
        image = root / 'view.jpg'
        image.write_bytes(raw)
        self.obs = self.session.evidence('observation', {'state': {}, 'dependencies': {'body': 'body1'},
            'images': {'camera': {'path': str(image), 'sha256': hashlib.sha256(raw).hexdigest()}},
            'instruction': 'original full task', 'env_step': 3})
        self.manager = ScriptedManager([('publish_materials', {'expected_version': 0, 'answer': 'prepared',
            'default_knowledge': []})])
        self.session.attach_manager(self.manager)
        self.session.manager.run('Prepare stable material', 'prepare')
        write_once(self.trace.root / 'report.json', {'status': 'PASS_episode_recorded_not_v1_acceptance'})

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def test_archive_has_no_inference_or_task_outcome_publication(self):
        before=len(self.manager.inputs)
        result=archive(self.session,{'prefix_replay':None},env_steps=3,env_limit=100)
        self.assertEqual(result['policy_cli_invocations'],0)
        self.assertEqual(result['robot_actions'],0)
        self.assertEqual(len(self.manager.inputs),before)
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM evidence WHERE kind='episode_result'").fetchone()[0],0)
        self.assertNotIn('official_success',{r[1] for r in self.store.db.execute('PRAGMA table_info(episode_records)')})
        self.assertEqual(self.store.revision,0)

    def receipt(self,tool='move_eef',arguments=None,stop=False):
        r=self.session.evidence('receipt',{'before_observation':self.session.current_observation['id'],
            'execution':'complete','executed_actions':0 if stop else 1,'env_start':3,'env_end':3 if stop else 4,
            'policy_stop':stop,'plan':{'trace':{'tool':tool,'arguments':arguments or {}}}})
        self.session.evidence('observation',{**self.session.current_observation['data'],'after_receipt':r['id']})
        return r

    def test_accepted_finish_preserves_conditional_outline_without_certifying_it(self):
        r=self.receipt()
        outline=[{'summary':'Observed transport after flat-head grasp','first_receipt':r['id'],'last_receipt':r['id'],
            'conditions':{'grasp':'flat head'},'unknowns':['Lock internals unobservable']}]
        self.receipt('finish_task',{'conclusion':'Visible goals supported','uncertainty':'Internal state unknown',
            'episode_outline':outline},True)
        result=archive(self.session,{},env_steps=4,env_limit=100)
        from snowball import episodes
        candidate=episodes.read(self.store,ids=[self.session.episode])[0]
        self.assertEqual(result['execution_termination'],'primary_completion_claim')
        self.assertEqual(candidate['stages'],outline)
        self.assertNotIn('official_success',candidate)
        self.assertFalse(candidate['reviewed'])

    def test_rejected_finish_does_not_become_the_archived_outline(self):
        self.session.evidence('policy_decision',{'tool':'finish_task','arguments':{'episode_outline':[{'summary':'Rejected speculative route'}]}})
        self.receipt('give_up',{'reason':'Still uncertain'},True)
        result=archive(self.session,{},env_steps=3,env_limit=100)
        from snowball import episodes
        self.assertEqual(result['execution_termination'],'primary_give_up')
        self.assertEqual(episodes.read(self.store,ids=[self.session.episode])[0]['stages'],[])

    def test_bad_optional_outline_keeps_raw_request_without_extra_calls(self):
        self.receipt('finish_task',{'episode_outline':[{'summary':'x'*5000}]},True)
        result=archive(self.session,{},env_steps=3,env_limit=100)
        self.assertIn('invalid_optional',result['outline_status'])
        self.assertEqual(len(self.manager.inputs),1)
        self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM evidence WHERE kind='receipt'").fetchone()[0],1)

    def test_hidden_horizon_is_public_resource_boundary_not_task_failure(self):
        result=archive(self.session,{},env_steps=100,env_limit=100)
        self.assertEqual(result['execution_termination'],'external_execution_limit')
        self.assertNotIn('success',result)

    def test_no_compulsory_terminal_turn_means_last_primary_call_is_available(self):
        from snowball.budget import CallBudget
        self.session.budget=CallBudget(Path(self.temp.name)/'p.jsonl',1)
        self.assertFalse(self.session.action_allowance_low())
        self.session.budget.reserve('last','policy')
        self.assertTrue(self.session.action_allowance_low())

    def test_previous_pointer_is_new_protocol_and_input_library_scoped(self):
        from snowball import episodes
        archive(self.session,{},env_steps=3,env_limit=100)
        pointer=episodes.previous_for_consolidation(self.store,'next_episode')
        self.assertEqual(pointer['source_episode'],self.session.episode)
        self.store.db.execute("UPDATE episode_records SET summary=json_remove(summary,'$.information_protocol')")
        self.assertIsNone(episodes.previous_for_consolidation(self.store,'next_episode'))

    def test_restore_preserves_task_and_committed_material_without_model_calls(self):
        new_trace=RunTrace(Path(self.temp.name)/'restoration',{})
        manager=ScriptedManager([])
        restored,manifest=restore_session(new_trace,self.store,self.trace.root,manager)
        self.assertEqual(restored.episode,self.trace.root.name)
        self.assertEqual(restored.task_instruction,'original full task')
        self.assertEqual(restored.current_observation['id'],self.obs['id'])
        self.assertEqual(restored.manager.version,1)
        self.assertFalse(manager.inputs)


if __name__=='__main__':unittest.main()
