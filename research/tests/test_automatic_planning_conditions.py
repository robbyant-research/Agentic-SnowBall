"""Public no-path conditioning through real SQLite/readout/native input packing.

All evidence is synthetic and temporary. Ranking is an offline double; native
dispatch is stopped before admission, so no model, simulator or robot is used.
"""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

from snowball import library, readout
from snowball.codex_cli import CodexCliClient
from snowball.knowledge import read_experience
from snowball.memory import MemoryStore
from snowball.session import MemorySession
from snowball.trace import RunTrace


class OfflineIndex:
    def __init__(self):self.calls=[]
    def rank(self,question,documents,**kwargs):
        self.calls.append((question,copy.deepcopy(documents)))
        return sorted(documents),{'encoder':'offline-test-double'}
    def close(self):pass


class AutomaticPlanningConditions(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.store=MemoryStore(self.root/'memory.sqlite');self.index=OfflineIndex()
        self.session=MemorySession(RunTrace(self.root/'episode',{}),self.store,
            task='synthetic task',dependencies={},retrieval_index=self.index)
        self.observation=self.session.evidence('observation',{'state':{}})

    def tearDown(self):
        self.session.close_retrieval();self.store.close();self.temp.cleanup()

    def add(self,identifier,conditions,*,refs=None,text=None,unknowns=None):
        with self.store.db:
            cur=self.store.db.execute('INSERT INTO reusable_knowledge(id,domain,family,question,text,conditions,params,'
                'dependencies,strength,use_hint,unknowns,refs,status) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (identifier,'body','geometry','Planner returned no path',
                 text or 'Replan from measured state; no path does not establish physical impossibility.',
                 json.dumps(conditions),'[]','{}','configuration','Check entry configuration before applying.',
                 json.dumps(unknowns or []),json.dumps(refs or []),'active'))
        return cur.lastrowid

    def plan(self,arm='left',status='Failure'):
        return self.session.evidence('planning_result',{
            'before_observation_id':self.observation['id'],'policy_call_index':2,
            'arm':arm,'status':status,'path_returned':False,'executed_actions':0})

    def answer(self):
        return self.session._automatic_experience()['automatic_experience']['answer']

    def events(self,kind):
        return [e['payload'] for path in sorted((self.session.trace.root/'events').glob('*.json'))
                if (e:=json.loads(path.read_text()))['kind']==kind]

    def test_conflict_is_review_only_in_actual_native_input_and_audit(self):
        s=self.session;conditions={'arm':'right','entry':'measured pose'}
        revision=self.add('right',conditions,unknowns=['Clearance remains unverified.'])
        s.context['arm']='right';original=copy.deepcopy(s.context);ref=self.plan('left')
        prefix={'version':1,'knowledge':[]}
        s.manager=SimpleNamespace(prepared=True,version=1,client=SimpleNamespace(budget=None),
            prefix_view=lambda:copy.deepcopy(prefix),material_scope=lambda:{})
        messages=[{'role':'user','content':[
            {'type':'text','text':'Synthetic current observation'},
            {'type':'text','text':'RGB_REFERENCE '+json.dumps({'observation_id':self.observation['id'],
                'camera':'head','temporal_role':'new_observation'})},
            {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,c3ludGhldGlj'}}]}]
        with patch('snowball.session.read_experience',wraps=read_experience) as query:
            s.refresh_context(messages,None)
            self.assertEqual(query.call_count,1)
            self.assertNotIn('conditions',query.call_args.kwargs)
            self.assertEqual(query.call_args.kwargs['_planning_no_path_arm'],'left')
            self.assertEqual(query.call_args.kwargs['limit'],1)
            self.assertFalse(query.call_args.kwargs['track_delivery'])
            # Serialize the real native prompt, then stop before any dispatch.
            with patch('snowball.codex_cli.subprocess.run',return_value=SimpleNamespace(stdout='offline')):
                client=CodexCliClient(self.root/'transport',executable=sys.executable)
            client.codex_home=self.root/'unused_native_home'
            client.knowledge_provider=lambda:copy.deepcopy(prefix)
            with patch('snowball.codex_cli.NativeDispatch',side_effect=RuntimeError('offline dispatch boundary')), \
                    patch('snowball.codex_cli.subprocess.Popen') as launch:
                with self.assertRaisesRegex(RuntimeError,'offline dispatch boundary'):
                    client.complete(messages,[{'function':{'name':'synthetic_tool','parameters':{'type':'object'}}}])
                launch.assert_not_called()
            prompt=json.loads(next((client.root/'cli').glob('*/input/prompt.txt')).read_text())
            packet=prompt['current_readout']['automatic_experience'];card=packet['answer']['records'][0]
            self.assertFalse(card['default_eligible'])
            self.assertEqual(card['applicability']['planning_arm_review']['current'],'left')
            self.assertEqual(card['conditions'],conditions)
            self.assertEqual(card['unknowns'],['Clearance remains unverified.'])
            self.assertTrue(card['statement_complete']);self.assertLessEqual(readout.size(packet),6144)
            self.assertEqual(packet['answer']['scope'],{'domain':None,'family':None,'roles':{},'mode':'search'})
            event=self.events('automatic_experience_query')[0]
            self.assertEqual(event['planning_result_ref'],ref['id'])
            self.assertEqual(event['conditions'],{'arm':'left'})
            self.assertEqual(event['read_handle'],packet['answer']['read_handle'])
            self.assertEqual(self.events('experience_query')[0]['answer']['records'][0],card)
            self.assertEqual(self.events('decision_materials')[0]['automatic_experience'],packet)
            self.assertFalse(readout.delivered_statement(s,'policy:'+s.episode,'knowledge','right',revision))
            # Delivery requires a digest of the actual assembled input.
            s.note_automatic_delivery(policy_call_index=3,native_attempt_id='synthetic',delivery={
                'native_attempt_id':'synthetic','automatic_experience_sha256':hashlib.sha256(
                    json.dumps(packet,sort_keys=True,ensure_ascii=False).encode()).hexdigest()})
            self.assertFalse(s._auto_last['statement_refs'][0]['default_eligible_at_delivery'])
            self.assertNotIn('automatic_experience',s._automatic_experience())
            self.assertEqual(query.call_count,1)
        self.assertEqual(s.context,original);self.assertEqual(s.manager.prefix_view(),prefix)
        self.assertEqual(len(self.index.calls),1)
        self.assertIn('"arm": "right"',self.index.calls[0][0])
        self.assertNotIn('"arm": "left"',self.index.calls[0][0])
        self.assertEqual(json.loads(self.store.db.execute('SELECT conditions FROM reusable_knowledge').fetchone()[0]),conditions)

    def test_both_directions_same_arm_and_unrestricted_transfer_remain_reachable(self):
        for current in ('left','right'):
            for source in ('left','right',None,'both','left or right with mirrored configuration'):
                with self.subTest(current=current,source=source):
                    self.store.db.execute('DELETE FROM reusable_knowledge')
                    conditions={} if source is None else {'arm':source}
                    text='Planner no path: transfer requires checking the mirrored entry configuration.'
                    self.add('candidate',conditions,text=text);self.plan(current)
                    card=self.answer()['records'][0]
                    conflict=source in ('left','right') and source!=current
                    self.assertEqual(card['default_eligible'],not conflict)
                    self.assertEqual('planning_arm_review' in card['applicability'],conflict)
                    self.assertEqual(card['conditions'],conditions);self.assertEqual(card['text'],text)

    def test_unknown_failed_arm_keeps_original_path_even_with_declared_context_arm(self):
        self.add('right',{'arm':'right'});self.session.context['arm']='left'
        for arm in (None,'unknown','both','LEFT',{'invalid':'left'}):
            with self.subTest(arm=arm):
                self.plan(arm)
                with patch('snowball.session.read_experience',wraps=read_experience) as query:
                    card=self.answer()['records'][0]
                self.assertNotIn('conditions',query.call_args.kwargs)
                self.assertNotIn('_planning_no_path_arm',query.call_args.kwargs)
                self.assertTrue(card['default_eligible'])
                self.assertNotIn('planning_arm_review',card['applicability'])

    def test_manual_query_and_actor_question_keep_existing_semantics(self):
        self.add('right',{'arm':'right'});s=self.session;s.context['arm']='left'
        manual=json.loads(s.query_experience({'question':'Planner returned no path','conditions':{'arm':'left'}}))
        s.queue_next_experience('Planner returned no path',wait_for_motion=False)
        for answer in (manual,self.answer()):
            self.assertTrue(answer['records'][0]['default_eligible'])
            self.assertNotIn('planning_arm_review',answer['records'][0]['applicability'])

    def test_tracking_and_success_do_not_enable_planning_review(self):
        self.add('right',{'arm':'right'});s=self.session;s.context['arm']='left'
        self.plan('left',status='Success');self.assertEqual(s._automatic_experience(),{})
        s.evidence('receipt',{'tracking':{'status':'interrupted'}})
        card=self.answer()['records'][0]
        self.assertTrue(card['default_eligible']);self.assertNotIn('planning_arm_review',card['applicability'])

    def test_order_unchanged_and_candidate_and_detail_continuations_keep_review(self):
        self.add('right_a',{'arm':'right'});self.add('right_b',{'arm':'right'})
        self.plan();answer=self.answer();first=answer['records'][0]
        ordinary,_=read_experience(self.session,question=answer['question'],conditions={'arm':'left'},limit=1)
        self.assertEqual(first['id'],ordinary['records'][0]['id'])
        self.assertTrue(ordinary['records'][0]['default_eligible'])
        for token in (answer['candidate_continuation'],first['continuation']):
            following,_=read_experience(self.session,continuation=token,budget_bytes=12000)
            card=following['records'][0]
            if 'fragment' in card:card=json.loads(card['fragment'])
            self.assertFalse(card['default_eligible'])
            self.assertEqual(card['applicability']['planning_arm_review']['current'],'left')

    def test_counter_references_limits_and_scope_survive_qualification(self):
        s=self.session
        s.dependencies['body']='synthetic-body'
        source=s.evidence('observation',{'state':{},'dependencies':dict(s.dependencies)})
        counter=self.store.submit({'op':'new','kind':'body','module':'geometry',
            'reading_role':'intrinsic_candidate','observed_entity':'robot_part','observable':'relative_geometry',
            'text':'A retry still failed at this entry.','conditions':{'arm':'right'},
            'reference_frame':'world','epistemic':'hypothesis','evidence':[source['id']]},
            allowed_sources=s.allowed,cutoff=s.cutoff,dependencies=s.dependencies,episode=s.episode)
        self.assertTrue(counter['accepted'],counter);library.organize_archive(self.store)
        refs=[{'type':'case','id':counter['claim_id'],'revision':counter['revision'],
               'relation':'counter','reason':'Retry failure limits the proposed recovery.'}]
        self.add('limited',{'arm':'right','entry':'sampled configuration'},refs=refs,
            unknowns=['Transfer has not been checked.'])
        self.plan();answer=self.answer();card=answer['records'][0]
        ordinary,_=read_experience(s,question=answer['question'],conditions={'arm':'left'},limit=1)
        expected=ordinary['records'][0]
        for key in ('conditions','unknowns','counter_cases','counter_sources','drill_down','domain','family','text','use'):
            self.assertEqual(card[key],expected[key])
        self.assertEqual(card['counter_cases'],1)
        self.assertEqual(card['counter_sources'][0]['author_reason'],refs[0]['reason'])
        self.assertFalse(card['counter_sources'][0]['statement_delivered_to_reader'])

    def test_oversized_conflict_keeps_complete_limits_in_navigation_continuation(self):
        limits=['Unverified entry constraint: '+('x'*7000)]
        self.add('large',{'arm':'right'},unknowns=limits);self.plan()
        packet=self.session._automatic_experience()['automatic_experience']
        self.assertLessEqual(readout.size(packet),6144)
        answer=packet['answer'];self.assertEqual(answer['records'],[])
        self.assertFalse(answer['navigation'][0]['statement_complete'])
        following,_=read_experience(self.session,continuation=answer['navigation'][0]['continuation'],
            budget_bytes=30000)
        card=following['records'][0]
        if 'fragment' in card:card=json.loads(card['fragment'])
        self.assertEqual(card['conditions'],{'arm':'right'});self.assertEqual(card['unknowns'],limits)
        self.assertFalse(card['default_eligible'])
        self.assertIn('planning_arm_review',card['applicability'])


if __name__=='__main__':unittest.main()
