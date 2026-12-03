"""Historical writes, exact owned revisions and source/processing boundaries."""
import json
import unittest
import tempfile
from pathlib import Path

from snowball import library
from snowball.memory import MemoryStore
from snowball.session import MemorySession
from snowball.terminal import archive
from snowball.trace import RunTrace
from manager_fixtures import ScriptedManager
import test_manager


class DeferredConsolidation(unittest.TestCase):
    setUp=test_manager.ManagerTests.setUp
    tearDown=test_manager.ManagerTests.tearDown
    observation=test_manager.ManagerTests.observation

    def patch_for(self,source):
        return {'op':'new','local':'c1','kind':'body','module':'geometry',
            'reading_role':'intrinsic_candidate','observed_entity':'robot_part',
            'observable':'relative_geometry','text':'A source-scoped candidate relation.',
            'conditions':{},'reference_frame':'world','epistemic':'hypothesis','evidence':[source]}

    def next_session(self):
        archive(self.session,{},env_steps=1,env_limit=100)
        previous=self.session.episode
        trace=RunTrace(Path(self.temp.name)/'next_episode',{})
        session=MemorySession(trace,self.store,task='different_next_task',
            dependencies={**self.deps,'body':'next_body'})
        current_prior=session.evidence('known_config',{'action_spec':'Current read-only configuration'})
        session.evidence('observation',{'state':{},'dependencies':dict(session.dependencies)})
        client=ScriptedManager([('publish_materials',{'expected_version':0,'answer':'Prepared','default_knowledge':[]})])
        session.attach_manager(client)
        session.manager.run('Prepare task and organize one useful prior response if needed.','prepare')
        return session,client,current_prior,previous

    def test_prepare_receives_true_previous_episode_when_task_changes(self):
        session,client,prior,previous=self.next_session()
        initial=json.loads(client.inputs[0][1]['content'])
        self.assertEqual(initial['processing_episode'],session.episode)
        self.assertEqual(initial['previous_episode_to_consolidate']['source_episode'],previous)
        self.assertEqual(initial['previous_episode_to_consolidate']['task'],'arbitrary')
        self.assertEqual(initial['episode_candidates'],[])

    def test_historical_hypothesis_uses_original_body_not_current_body(self):
        session,client,prior,previous=self.next_session()
        manager=session.manager
        manager.allowed={self.post['id']}
        result,_=manager._publish({'expected_version':1,'answer':'Scoped historical candidate',
            'memory_patch':[self.patch_for(self.post['id'])],
            'dispositions':[{'case':'c1','action':'keep','reason':'A candidate, not a calibrated relation.'}]})
        revision=result['memory_updates'][0]['revision']
        pins=json.loads(self.store.db.execute('SELECT dependencies FROM claims WHERE revision=?',(revision,)).fetchone()[0])
        self.assertEqual(pins['body'],self.deps['body'])
        self.assertNotEqual(pins['body'],session.dependencies['body'])

    def test_current_public_configuration_is_readable_but_not_historical_support(self):
        session,client,prior,previous=self.next_session()
        manager=session.manager
        manager.allowed={prior['id']}
        self.assertEqual(manager._record(prior['id'])['kind'],'known_config')
        before=self.store.revision
        with self.assertRaisesRegex(ValueError,'source_not_exposed'):
            manager._publish({'expected_version':1,'answer':'Invalid cross-episode support',
                'memory_patch':[self.patch_for(prior['id'])],
                'dispositions':[{'case':'c1','action':'keep','reason':'Candidate'}]})
        self.assertEqual(self.store.revision,before)

    def test_owned_case_exact_read_does_not_raise_global_snapshot_watermark(self):
        def add_case(text):
            proposal=self.patch_for(self.post['id']);proposal.pop('local');proposal['text']=text
            result=self.store.submit(proposal,allowed_sources=self.session.allowed,
                cutoff=self.session.source_frontier(),dependencies=self.deps,episode=self.session.episode)
            self.assertTrue(result['accepted'],result)
            return result
        first=add_case('First owned geometry candidate')
        other=add_case('Different concurrent geometry candidate')
        library.organize_archive(self.store)
        args=dict(context={},dependencies=self.deps,episode=self.session.episode,at=0,
            evidence_cutoff=self.session.source_frontier(),include_unresolved=True)
        with self.assertRaisesRegex(ValueError,'Unknown case revision'):
            self.store.read('',claim_refs=[{'id':first['claim_id'],'revision':first['revision']}],**args)
        result=self.store.read('',claim_refs=[{'id':first['claim_id'],'revision':first['revision']}],
            owned_versions={first['claim_id']:first['revision']},**args)
        candidates=result['selected']+result['historical_events']+result['review_required']
        self.assertIn(first['claim_id'],[r['id'] for r in candidates])
        with self.assertRaisesRegex(ValueError,'Unknown case revision'):
            self.store.read('',claim_refs=[{'id':other['claim_id'],'revision':other['revision']}],
                owned_versions={first['claim_id']:first['revision']},**args)

    def test_new_case_cannot_publish_a_simulator_counter_proposition(self):
        proposal=self.patch_for(self.post['id']);proposal.pop('local')
        proposal['text']='env_step increased from 0 to 93, therefore complete.'
        result=self.store.submit(proposal,allowed_sources=self.session.allowed,
            cutoff=self.session.source_frontier(),dependencies=self.deps,episode=self.session.episode)
        self.assertFalse(result['accepted'])
        self.assertIn('observable_physical_information',result['reason'])

    def test_private_previous_outcome_does_not_change_next_prepare_input(self):
        def scenario(label):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);store=MemoryStore(root/'memory.sqlite')
                old=MemorySession(RunTrace(root/'previous_episode',{}),store,task='old_task',dependencies={'body':'b1'})
                old.evidence('known_config',{'action_spec':'Public robot config'})
                before=old.evidence('observation',{'state':{},'dependencies':{'body':'b1'}})
                receipt=old.evidence('receipt',{'execution':'complete','executed_actions':1,
                    'before_observation':before['id'],'env_start':0,'env_end':1})
                old.evidence('observation',{'state':{},'dependencies':{'body':'b1'},'after_receipt':receipt['id']})
                old.trace.event('evaluation',{'official_success':label},visibility='private')
                archive(old,{},env_steps=1,env_limit=100)
                new=MemorySession(RunTrace(root/'next_episode',{}),store,task='next_task',dependencies={'body':'b1'})
                new.evidence('known_config',{'action_spec':'Public robot config'})
                new.evidence('observation',{'state':{},'dependencies':{'body':'b1'}})
                client=ScriptedManager([('publish_materials',{'expected_version':0,'answer':'Prepared','default_knowledge':[]})])
                new.attach_manager(client);new.manager.run('Prepare next task','prepare')
                result=client.inputs
                store.close()
                return result
        self.assertEqual(scenario(True),scenario(False))


if __name__=='__main__':unittest.main()
