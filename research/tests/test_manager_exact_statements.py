"""Bounded complete K reads should not need a model turn solely for packet splitting."""
import unittest
import test_knowledge_support_projection as fixtures
from snowball.readout import size


class ManagerExactStatements(unittest.TestCase):
    setUp=fixtures.KnowledgeSupportProjection.setUp
    tearDown=fixtures.KnowledgeSupportProjection.tearDown
    observation=fixtures.KnowledgeSupportProjection.observation
    attach=fixtures.KnowledgeSupportProjection.attach
    add_body_case=fixtures.KnowledgeSupportProjection.add_body_case
    manager=fixtures.KnowledgeSupportProjection.manager
    op=fixtures.KnowledgeSupportProjection.op
    write=fixtures.KnowledgeSupportProjection.write
    canonical_ref=fixtures.KnowledgeSupportProjection.canonical_ref

    def pair(self):
        cases=[self.add_body_case(text='Scoped body observation '+str(i)) for i in range(2)]
        ids=[]
        for i,case in enumerate(cases):
            op=self.op([self.canonical_ref(case)],question='Which sampled relation '+str(i)+' needs checking?',
                text=('Limited candidate relation. '*50).strip(),
                use=('Check the matching public body relation. '*12).strip(),
                unknowns=['Repeatability and unmeasured contact remain unresolved.'])
            with self.store.db:item=self.write(op,[case])
            ids.append(item['id'])
        return ids

    def test_pair_is_complete_without_extra_permissions_and_explicit_budget_is_respected(self):
        ids=self.pair();m=self.manager();args={'level':'knowledge','ids':ids,'view':'statement'}
        small=m._search({**args,'budget_bytes':6000})
        self.assertEqual(small['status'],'partial')
        self.assertTrue(small.get('selection_continuation'))
        complete=m._search(args)
        self.assertEqual(args,{'level':'knowledge','ids':ids,'view':'statement'})
        self.assertEqual({r['id'] for r in complete['records']},set(ids))
        self.assertTrue(all(r['statement_complete'] and not r['complete_record'] for r in complete['records']))
        self.assertNotIn('selection_continuation',complete)
        self.assertLessEqual(size(complete),8192)
        m._admit(complete)
        self.assertFalse(m.allowed);self.assertFalse(m.visible_revisions);self.assertFalse(m.visible_knowledge)
        self.assertEqual(set(m.selectable_knowledge),set(ids))
        again=m._search({**args,'budget_bytes':6000})
        self.assertEqual(again['status'],'partial')
        rest=m._search({'level':'knowledge','view':'statement','continuation':small['selection_continuation']})
        combined=small['records']+rest['records']
        strip=lambda rs:{r['id']:{k:v for k,v in r.items() if k!='continuation'} for r in rs}
        self.assertEqual(strip(combined),strip(complete['records']))

    def test_larger_pair_remains_paged_without_silent_truncation(self):
        ids=self.pair()
        # Add explicit uncertainty, preserving every field rather than trimming to fit.
        with self.store.db:
            self.store.db.execute('UPDATE reusable_knowledge SET unknowns=?',
                ('["'+('Unknown boundary remains. '*80)+'"]',))
        m=self.manager();result=m._search({'level':'knowledge','ids':ids,'view':'statement'})
        self.assertLessEqual(size(result),8192)
        self.assertTrue(result.get('selection_continuation') or any(r.get('view')=='statement_page' for r in result['records']))
        already_delivered=set(m.selectable_knowledge)
        m._admit(result)
        self.assertFalse(m.allowed);self.assertFalse(m.visible_revisions)
        delivered={r['id'] for r in result['records'] if r.get('statement_complete')}
        self.assertEqual(set(m.selectable_knowledge),already_delivered|delivered)

    def test_detail_and_auto_keep_the_original_budget_and_view(self):
        ids=self.pair();m=self.manager()
        for view in ('detail','auto'):
            with self.subTest(view=view):
                result=m._search({'level':'knowledge','ids':ids,'view':view})
                self.assertEqual(result['status'],'partial')
                self.assertLessEqual(size(result),6000)
                self.assertTrue(result.get('selection_continuation'))
                self.assertTrue(all(r.get('complete_record') for r in result['records']))

    def test_single_oversized_statement_does_not_grant_completion_from_first_page(self):
        ids=self.pair()
        with self.store.db:
            self.store.db.execute('UPDATE reusable_knowledge SET unknowns=?',
                ('["'+('Unknown boundary remains. '*350)+'"]',))
        m=self.manager();result=m._search({'level':'knowledge','ids':ids,'view':'statement'})
        self.assertLessEqual(size(result),8192)
        self.assertEqual(result['records'][0]['view'],'statement_page')
        m._admit(result)
        self.assertFalse(m.allowed);self.assertFalse(m.visible_revisions)
        self.assertFalse(m.visible_knowledge);self.assertFalse(m.selectable_knowledge)
