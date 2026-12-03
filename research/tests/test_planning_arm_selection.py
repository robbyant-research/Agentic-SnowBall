"""Stable no-path demotion: real SQLite BM25 and deterministic dense ranks.

Run with TMPDIR inside the draft. No simulator, model, or external data is used.
"""
import copy
import json
import unittest
from unittest.mock import patch

from snowball import hybrid, library, readout
from snowball.knowledge import read_experience
import test_automatic_planning_conditions as fixtures


class PlanningArmSelection(unittest.TestCase):
    setUp=fixtures.AutomaticPlanningConditions.setUp
    tearDown=fixtures.AutomaticPlanningConditions.tearDown
    add=fixtures.AutomaticPlanningConditions.add
    plan=fixtures.AutomaticPlanningConditions.plan
    answer=fixtures.AutomaticPlanningConditions.answer
    events=fixtures.AutomaticPlanningConditions.events

    def ranked_pool(self):
        # Same token lengths: actual BM25 ties break by revision, dense by ID.
        for name,arm in [('b','right'),('c','unknown'),('d','left'),('a','left'),('z','right')]:
            self.add(name,{'arm':arm})

    def automatic(self,arm='left'):
        captured=[];select=hybrid.selection
        def capture(*args,**kwargs):
            chosen=select(*args,**kwargs);captured.append(copy.deepcopy(chosen));return chosen
        self.plan(arm)
        with patch('snowball.hybrid.selection',side_effect=capture):
            packet=self.session._automatic_experience()['automatic_experience']
        return packet,captured[0]

    def follow(self,answer,*,budget=6000):
        cards=list(answer['records'])
        for _ in range(20):
            token=answer.get('candidate_continuation')
            if token is None:return cards
            answer,_=read_experience(self.session,continuation=token,limit=1,
                budget_bytes=budget,track_delivery=False)
            cards.extend(answer['records'])
        self.fail('Candidate continuation did not finish')

    def test_real_bm1_dense5_opposite_yields_slot_to_bm2_dense1(self):
        self.ranked_pool();s=self.session;s.context['entry']='measured'
        before=[tuple(r) for r in self.store.db.execute('SELECT * FROM reusable_knowledge ORDER BY revision')]
        packet,chosen=self.automatic();answer=packet['answer']
        ordinary,_=read_experience(s,question=answer['question'],limit=1,track_delivery=False)
        audits=self.events('experience_query');scoped=audits[0]['readout'];base=audits[1]['readout']
        ranks={r['id']:(r['bm_rank'],r['dense_rank']) for r in scoped['ordered_candidates']}
        self.assertEqual(ranks['z'],(1,5));self.assertEqual(ranks['a'],(2,1))
        self.assertEqual(ordinary['records'][0]['id'],'z')
        self.assertEqual(answer['records'][0]['id'],'a');self.assertTrue(answer['records'][0]['default_eligible'])
        base_order=[r['id'] for r in base['ordered_candidates']]
        expected=[i for i in base_order if i not in ('z','b')]+[i for i in base_order if i in ('z','b')]
        self.assertEqual([r['id'] for r in scoped['ordered_candidates']],expected)
        identity=lambda refs:{(r['id'],r['revision'],r['bm_rank'],r['dense_rank']) for r in refs}
        self.assertEqual(identity(scoped['ordered_candidates']),identity(base['ordered_candidates']))
        self.assertEqual(self.index.calls[0],self.index.calls[1])  # query and full dense corpus unchanged
        self.assertEqual(audits[0]['conditions'],{})
        auto=self.events('automatic_experience_query')[0]
        self.assertEqual(auto['conditions'],{'arm':'left'})
        self.assertEqual(auto['read_handle'],answer['read_handle'])
        self.assertEqual(scoped['planning_no_path_arm'],'left')
        self.assertEqual(scoped['ordered_candidates'],chosen['ordered'])
        self.assertEqual(s.context,{'task':'synthetic task','entry':'measured'})
        token=answer['candidate_continuation']
        frozen,_=s._read_continuations[token]
        self.assertEqual(frozen['ordered'],chosen['ordered'])
        self.assertEqual(frozen['planning_no_path_arm'],'left')
        with self.assertRaisesRegex(ValueError,'another reader'):
            read_experience(s,continuation=token,reader_owner='manager:other',track_delivery=False)
        cards=self.follow(answer)
        self.assertEqual([r['id'] for r in cards],expected)
        for card in cards:
            self.assertEqual(card['default_eligible'],card['id'] not in ('z','b'))
        self.assertEqual(len(self.index.calls),2)  # continuations perform no new retrieval
        self.assertFalse(getattr(s,'_statement_deliveries',set()))
        self.assertEqual(before,[tuple(r) for r in self.store.db.execute('SELECT * FROM reusable_knowledge ORDER BY revision')])

    def test_unknown_failed_arm_preserves_base_order_and_candidates(self):
        self.ranked_pool();packet,chosen=self.automatic('unknown')
        ordinary,_=read_experience(self.session,question=packet['answer']['question'],limit=1,track_delivery=False)
        self.assertNotIn('planning_no_path_arm',chosen)
        self.assertEqual(packet['answer']['records'],ordinary['records'])
        self.assertEqual(self.index.calls[0],self.index.calls[1])

    def test_unrestricted_legacy_and_structurally_revised_migration_precede_opposite(self):
        self.add('migrated',{'arm':'right'})
        current=self.add('migrated',{'arm':'left'},text='Replanning transfer to the left was checked under this entry.')
        for name,conditions in [('unrestricted',{}),('legacy',{'arm':'unknown'}),('both',{'arm':'both'})]:
            self.add(name,conditions)
        self.add('opposite',{'arm':'right'},text='Replanning may transfer to the left; inspect evidence first.')
        packet,chosen=self.automatic();cards=self.follow(packet['answer'])
        self.assertEqual(len(cards),5)
        self.assertEqual(cards[-1]['id'],'opposite');self.assertFalse(cards[-1]['default_eligible'])
        migrated=next(c for c in cards if c['id']=='migrated')
        self.assertEqual(migrated['revision'],current);self.assertTrue(migrated['default_eligible'])
        self.assertEqual({r['id'] for r in chosen['ordered'] if r.get('planning_arm_opposite')},{'opposite'})
        self.assertTrue(all(c['default_eligible'] for c in cards[:-1]))

    def test_all_opposite_stays_ordered_nondefault_and_continuable(self):
        for name in ('b','c','a'):self.add(name,{'arm':'right'})
        packet,chosen=self.automatic();answer=packet['answer']
        ordinary,_=read_experience(self.session,question=answer['question'],limit=1,track_delivery=False)
        self.assertEqual(answer['records'][0]['id'],ordinary['records'][0]['id'])
        cards=self.follow(answer)
        self.assertEqual([c['id'] for c in cards],[r['id'] for r in chosen['ordered']])
        self.assertTrue(all(not c['default_eligible'] and c['applicability']['planning_arm_review']['current']=='left' for c in cards))
        detail,_=read_experience(self.session,continuation=cards[-1]['continuation'],budget_bytes=12000,track_delivery=False)
        self.assertFalse(json.loads(detail['records'][0]['fragment'])['default_eligible'])

    def test_invalid_public_planning_result_never_raises_or_invents_arm_scope(self):
        self.add('right',{'arm':'right'})
        for value in (None,[],{},'legacy',{'data':None},{'data':[]},
                {'data':{'status':[]},'id':'x','sequence':2},
                {'data':{'status':'Failure','arm':'left'},'id':'x','sequence':'bad'},
                {'data':{'status':'Failure','arm':'left'},'id':'','sequence':2},
                {'data':{'status':'Failure','arm':'left'},'id':'x','sequence':0},
                {'data':{'status':'Failure','arm':'left'},'sequence':2}):
            with self.subTest(value=value):
                self.session.last_planning_result=value
                self.assertEqual(self.session._automatic_experience(),{})
        self.assertEqual(self.index.calls,[])

    def test_legacy_card_shapes_preserve_source_and_never_restore_false_default(self):
        self.add('right',{'arm':'right'});original=library.knowledge_view
        for legacy in (None,[], 'unknown'):
            for missing in (False,True):
                with self.subTest(legacy=legacy,missing=missing):
                    sources=[]
                    def legacy_card(*args,**kwargs):
                        card=original(*args,**kwargs)
                        card['conditions']=legacy;card['applicability']=legacy
                        if missing:card.pop('conditions');card.pop('applicability')
                        sources.append((card,copy.deepcopy(card)));return card
                    with patch('snowball.library.knowledge_view',side_effect=legacy_card):
                        packet,_=self.automatic()
                    card=packet['answer']['records'][0]
                    self.assertFalse(card['default_eligible'])
                    self.assertEqual(card['applicability']['planning_arm_review']['source'],'right')
                    self.assertEqual(sources[0][0],sources[0][1])

    def test_hybrid_failure_has_no_unqualified_lexical_fallback_or_retry(self):
        self.add('right',{'arm':'right'});self.plan()
        with patch.object(self.index,'rank',side_effect=RuntimeError('offline dense failure')) as rank, \
                patch('snowball.session.read_experience',wraps=read_experience) as query:
            answer=self.answer()
            self.assertEqual(answer['status'],'unavailable');self.assertEqual(answer['records'],[])
            self.assertEqual(query.call_count,1);self.assertEqual(rank.call_count,1)
            self.answer();self.assertEqual(query.call_count,1)

    def test_malformed_sql_conditions_fail_open_without_false_default_advice(self):
        self.add('legacy',{})
        for conditions in (None,[], 'legacy text'):
            with self.subTest(conditions=conditions):
                self.store.db.execute('UPDATE reusable_knowledge SET conditions=?',
                    (json.dumps(conditions),))
                self.plan()
                answer=self.answer()
                self.assertEqual(answer['status'],'unavailable')
                self.assertEqual(answer['records'],[])

    def render_at(self,chosen,budget,padding,identifier):
        self.store.db.execute('UPDATE reusable_knowledge SET unknowns=? WHERE id=?',
            (json.dumps(['Unverified limit '+('x'*padding)]),identifier))
        return hybrid.render(self.session,chosen,offset=0,budget_bytes=budget,limit=1)[0]

    def largest_fitting_padding(self,chosen,budget,identifier):
        lo,hi=0,8000
        while lo<hi:
            mid=(lo+hi+1)//2
            answer=self.render_at(chosen,budget,mid,identifier)
            if any(c['id']==identifier for c in answer['records']):lo=mid
            else:hi=mid-1
        return lo

    def test_6144_boundary_demoted_head_cannot_displace_compatible_statement(self):
        self.add('a',{'arm':'left'});self.add('z',{'arm':'right'})
        packet,chosen=self.automatic();budget=6144-(readout.size(packet)-readout.size(packet['answer']))
        ranks={r['id']:(r['bm_rank'],r['dense_rank']) for r in chosen['ordered']}
        self.assertEqual(ranks,{'a':(2,1),'z':(1,2)})
        opposite_nav=next(n for n in packet['answer']['navigation'] if n['id']=='z')
        padding=self.largest_fitting_padding(chosen,budget,'a')
        answer=self.render_at(chosen,budget,padding,'a')
        self.assertEqual([c['id'] for c in answer['records']],['a'])
        self.assertLessEqual(readout.size({**packet,'answer':answer}),6144)
        self.assertNotIn('z',[n['id'] for n in answer['navigation']])
        self.assertGreater(readout.size({**answer,'navigation':[*answer['navigation'],opposite_nav]}),budget)
        self.assertEqual(answer['omitted_candidates'],1)
        following,_=read_experience(self.session,continuation=answer['candidate_continuation'],
            budget_bytes=budget,limit=1,track_delivery=False)
        self.assertEqual(following['records'][0]['id'],'z')
        self.assertFalse(following['records'][0]['default_eligible'])
        over=self.render_at(chosen,budget,padding+1,'a')
        self.assertNotIn('a',[c['id'] for c in over['records']])
        nav=next(n for n in over['navigation'] if n['id']=='a')
        full,_=read_experience(self.session,continuation=nav['continuation'],budget_bytes=30000,track_delivery=False)
        restored=json.loads(full['records'][0]['fragment'])
        self.assertEqual(restored['unknowns'],['Unverified limit '+('x'*(padding+1))])

    def test_6144_fallback_preserves_limits_and_lossless_navigation(self):
        self.add('right',{'arm':'right'});packet,chosen=self.automatic()
        budget=6144-(readout.size(packet)-readout.size(packet['answer']))
        base=copy.deepcopy(chosen);base.pop('planning_no_path_arm');base['policy_id']=hybrid.POLICY
        for ref in base['ordered']:ref.pop('planning_arm_opposite',None)
        padding=self.largest_fitting_padding(base,budget,'right')
        legacy=self.render_at(base,budget,padding,'right')
        answer=self.render_at(chosen,budget,padding,'right')
        self.assertEqual(legacy['interpretation'],answer['interpretation'])
        self.assertEqual(answer['status'],'navigation_only')
        self.assertEqual(answer['records'],[])
        self.assertLessEqual(readout.size({**packet,'answer':answer}),6144)
        nav=next(n for n in answer['navigation'] if n['id']=='right')
        full,_=read_experience(self.session,continuation=nav['continuation'],budget_bytes=30000,track_delivery=False)
        restored=json.loads(full['records'][0]['fragment'])
        self.assertEqual(restored['unknowns'],['Unverified limit '+('x'*padding)])
        self.assertFalse(restored['default_eligible'])
        self.assertEqual(restored['applicability']['planning_arm_review'],{'current':'left'})

    def test_oversized_opposite_reports_its_delivered_navigation(self):
        self.add('right',{'arm':'right'});packet,chosen=self.automatic()
        budget=6144-(readout.size(packet)-readout.size(packet['answer']))
        answer=self.render_at(chosen,budget,10000,'right')
        self.assertEqual(answer['status'],'navigation_only')
        self.assertEqual(answer['records'],[])
        self.assertEqual([r['id'] for r in answer['navigation']],['right'])
        self.assertTrue(answer['navigation'][0]['exact_read_required'])
        self.assertLessEqual(readout.size({**packet,'answer':answer}),6144)


if __name__=='__main__':unittest.main()
