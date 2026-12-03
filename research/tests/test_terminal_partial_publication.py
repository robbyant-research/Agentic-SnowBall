"""Partial commits retain evidence permissions but never certify final completion."""
import copy
import json
from pathlib import Path
import unittest

import test_promotion as fixtures
from snowball.budget import CallBudget


class PartialPublicationTests(unittest.TestCase):
    setUp=fixtures.PromotionTests.setUp
    tearDown=fixtures.PromotionTests.tearDown
    observation=fixtures.PromotionTests.observation
    attach=fixtures.PromotionTests.attach
    case_patch=fixtures.PromotionTests.case_patch
    op=fixtures.PromotionTests.op

    def group(self):
        return {'memory_patch':[self.case_patch()], 'dispositions':[
            {'case':'c1','action':'keep','reason':'Only a scoped source observation.'}]}

    def manager(self):
        m=self.attach([fixtures.publish(0)])
        m.run('Prepare','prepare')
        m.purpose='learn';self.session.episode_ended=True
        m.allowed={self.post['id']}
        return m

    def test_partial_commit_duplicate_handle_and_later_real_id_reference(self):
        m=self.manager();group=self.group()
        result,done=m._publish_groups({'expected_version':m.version,'answer':'Scoped','complete':False,'groups':[group]})
        self.assertFalse(done);self.assertEqual(result['status'],'PASS')
        case=result['memory_updates'][0];revision=self.store.revision
        same,done=m._publish_groups({'expected_version':m.version,'answer':'Same','complete':False,'groups':[group]})
        self.assertFalse(done);self.assertTrue(same['committed_groups'][0]['already_committed'])
        self.assertEqual(self.store.revision,revision)
        changed=copy.deepcopy(group);changed['memory_patch'][0]['text']='A different claim with an already used handle.'
        bad,done=m._publish_groups({'expected_version':m.version,'answer':'Reject','complete':False,'groups':[changed]})
        self.assertFalse(done);self.assertEqual(bad['issues'][0]['code'],'committed_handle_changed')
        final,done=m._publish_groups({'expected_version':m.version,'answer':'Final candidate','groups':[{
            'knowledge_ops':[self.op([{'type':'case','id':case['claim_id'],'relation':'support','reason':'Scoped hypothesis only'}])]}]})
        self.assertTrue(done,final);self.assertEqual(len(final['knowledge_updates']),1)

    def test_partial_continues_same_request_reads_and_only_final_is_remembered(self):
        turns=[('read_evidence',{'ids':[self.post['id']]}),
            fixtures.publish(0,complete=False,groups=[self.group()]),
            ('read_evidence',{'ids':[self.before['id']]}),fixtures.publish(1)]
        m=self.attach(turns);self.session.episode_ended=True
        result=m.run('Check scoped response','learn')
        self.assertTrue(result['complete']);self.assertEqual(len(self.client.inputs),4)
        self.assertIn(self.before['id'],m.allowed);self.assertIn(self.post['id'],m.allowed)
        events=[json.loads(Path(json.loads(line)['path']).read_text()) for line in (self.trace.root/'events.jsonl').read_text().splitlines()]
        self.assertEqual(sum(e['kind']=='management_request' for e in events),1)
        pubs=[e for e in events if e['kind']=='manager_group_publication']
        completions=[e for e in events if e['kind']=='manager_tool_result' and e['payload']['tool']=='publish_materials']
        self.assertFalse(m.remember_completed_result(pubs[0],completions[0]))
        self.assertEqual(m.previous_result['publication'],pubs[-1]['id'])

    def test_online_partial_and_last_call_partial_are_rejected_before_writes(self):
        m=self.manager();m.purpose='review'
        args={'expected_version':m.version,'answer':'Partial','complete':False,'groups':[self.group()]}
        with self.assertRaisesRegex(ValueError,'ended-episode'):m._publish_groups(args)
        m.purpose='learn';self.session.episode_ended=False
        with self.assertRaisesRegex(ValueError,'ended-episode'):m._publish_groups(args)
        self.session.episode_ended=True
        self.client.budget=CallBudget(Path(self.temp.name)/'manager.jsonl',1)
        self.client.budget.reserve('last','manager')
        with self.assertRaisesRegex(ValueError,'final manager call'):m._publish_groups(args)
        self.assertEqual(self.store.revision,0)

    def test_partial_pending_targets_are_required_only_at_final(self):
        m=self.manager();m.targets={'pending':1}
        partial,done=m._publish_groups({'expected_version':m.version,'answer':'Still checking','complete':False})
        self.assertFalse(done);self.assertEqual(partial['issues'],[]);self.assertEqual(m.targets,{'pending':1})
        final,done=m._publish_groups({'expected_version':m.version,'answer':'Unresolved'})
        self.assertFalse(done);self.assertEqual(final['issues'][0]['code'],'undisposed_targets')

    def test_interruption_after_partial_retains_commits_without_completed_interpretation(self):
        def interrupted(messages):raise RuntimeError('Simulated unknown: never resend')
        self.attach([('read_evidence',{'ids':[self.post['id']]}),
            fixtures.publish(0,complete=False,groups=[self.group()]),interrupted])
        self.session.episode_ended=True
        with self.assertRaisesRegex(RuntimeError,'never resend'):self.session.manager.run('Scoped process','learn')
        self.assertEqual(self.store.revision,1)
        self.assertIsNone(self.session.manager.previous_result)
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM publication_groups').fetchone()[0],1)


if __name__=='__main__':unittest.main()
