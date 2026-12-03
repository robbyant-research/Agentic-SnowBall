"""Next-decision retrieval: exact delivery, stable prefix and explicit re-query."""
import copy,json,unittest,hashlib
from unittest.mock import patch
import test_promotion as p
from snowball import readout

class AutomaticExperience(unittest.TestCase):
    setUp=p.PromotionTests.setUp
    tearDown=p.PromotionTests.tearDown
    observation=p.PromotionTests.observation
    add_body_case=p.PromotionTests.add_body_case
    op=p.PromotionTests.op
    canonical_ref=p.PromotionTests.canonical_ref
    write=p.PromotionTests.write
    attach=p.PromotionTests.attach
    manager=p.PromotionTests.manager

    def delivered(self,s,index=2):
        packet=s._auto_packet
        delivery={"native_attempt_id":"native","automatic_experience_sha256":hashlib.sha256(json.dumps(packet,sort_keys=True,ensure_ascii=False).encode()).hexdigest()}
        s.note_automatic_delivery(policy_call_index=index,native_attempt_id="native",delivery=delivery)

    def knowledge(self):
        case=self.add_body_case(text='Return trajectory is conditional on the measured start.')
        return self.write(self.op([self.canonical_ref(case)],question='Return to home?',
            text='Inspect the measured arm state before returning home.',unknowns=['New configuration transfer is untested.']),[case])

    def test_wait_answer_once_delivery_pointer_and_explicit_requery(self):
        k=self.knowledge();s=self.session;m=self.manager();prefix=copy.deepcopy(m.prefix_view())
        s.queue_next_experience('How should I return home from a measured start?',wait_for_motion=True)
        self.assertEqual(s._automatic_experience(),{})
        s.evidence('receipt',{'execution':'complete','executed_actions':1})
        first=s._automatic_experience();envelope=first['automatic_experience']
        self.assertLessEqual(readout.size(envelope),6144)
        records=envelope['answer']['records'];self.assertTrue(records)
        record=records[0];self.assertEqual(record['id'],k['id'])
        self.assertIn('unknowns',record);self.assertIn('default_eligible',record)
        self.assertFalse(readout.delivered_statement(s,'policy:'+s.episode,'knowledge',k['id'],k['revision']))
        s.note_automatic_delivery(policy_call_index=1,native_attempt_id='wrong')
        self.assertIsNotNone(s._auto_packet)
        self.delivered(s)
        self.assertTrue(readout.delivered_statement(s,'policy:'+s.episode,'knowledge',k['id'],k['revision']))
        following=s._automatic_experience();self.assertNotIn('automatic_experience',following)
        nav=following['automatic_experience_navigation'];self.assertTrue(nav['navigation_only'])
        self.assertFalse(nav['statement_complete']);self.assertLessEqual(readout.size(nav),512)
        self.assertEqual(m.prefix_view(),prefix)
        s.queue_next_experience('How should I return home from a measured start?',wait_for_motion=False)
        again=s._automatic_experience()['automatic_experience']
        self.assertNotEqual(again['question_instance'],envelope['question_instance'])
        self.assertEqual(again['answer']['records'][0]['id'],k['id'])

    def test_anomaly_replaces_stale_question_and_no_repeat_query(self):
        self.knowledge();s=self.session
        s.queue_next_experience('Where should I put the cup?',wait_for_motion=True)
        receipt=s.evidence('receipt',{'tracking':{'status':'interrupted','intervention':True}})
        first=s._automatic_experience()['automatic_experience']
        self.assertEqual(first['source'],'development_software_probe')
        self.assertIsNone(s._auto_pending)
        self.delivered(s,3)
        self.assertNotIn('automatic_experience',s._automatic_experience())
        self.assertIn(receipt['id'],s._auto_seen_anomalies)

    def test_query_failure_is_visible_and_does_not_claim_delivery(self):
        s=self.session;s.queue_next_experience('Return home?',wait_for_motion=False)
        with patch('snowball.session.read_experience',side_effect=RuntimeError('index unavailable')):
            result=s._automatic_experience()['automatic_experience']
        self.assertEqual(result['answer']['status'],'unavailable')
        self.assertEqual(result['answer']['records'],[])
        self.delivered(s,4)
        self.assertEqual(s._auto_last['statement_refs'],[])

    def test_requested_knowledge_id_uses_the_existing_exact_read(self):
        knowledge = self.knowledge()
        session = self.session
        session.exact_next_knowledge = True
        question = f'Which comparison would resolve this different pose? Retrieve {knowledge["id"]}.'
        session.queue_next_experience(question, wait_for_motion=True)
        self.assertEqual(session._automatic_experience(), {})
        session.evidence('receipt', {'execution': 'complete', 'executed_actions': 1})
        answer = session._automatic_experience()['automatic_experience']['answer']
        self.assertEqual(answer['question'], question)
        record, = answer['records']
        self.assertEqual((record['id'], record['revision']), (knowledge['id'], knowledge['revision']))
        self.assertTrue(record['statement_complete'])
        self.assertIn('unknowns', record)
        self.assertIn('applicability', record)
        self.assertLessEqual(readout.size(session._auto_packet), 6144)

    def test_exact_read_keeps_missing_id_unavailable_at_the_source_frontier(self):
        knowledge = self.knowledge()
        session = self.session
        session.exact_next_knowledge = True
        session.queue_next_experience(f'Retrieve {knowledge["id"]}.', wait_for_motion=False)
        with patch.object(session, 'source_frontier', return_value={}):
            answer = session._automatic_experience()['automatic_experience']['answer']
        self.assertEqual(answer['status'], 'unavailable')
        self.assertEqual(answer['records'], [])

    def test_selector_requires_enabled_actor_and_explicit_final_request(self):
        session = self.session
        for enabled, question in (
            (False, 'Retrieve n000000000000000.'),
            (True, 'Is there another candidate besides n000000000000000?'),
            (True, 'Do not Retrieve n000000000000000.'),
        ):
            with self.subTest(enabled=enabled, question=question):
                session.exact_next_knowledge = enabled
                session.queue_next_experience(question, wait_for_motion=False)
                with patch('snowball.session.read_experience', return_value=({'records': []}, [])) as read:
                    session._automatic_experience()
                self.assertNotIn('ids', read.call_args.kwargs)

    def test_envelope_overflow_is_explicit_unavailable(self):
        s=self.session;s.queue_next_experience('Return home?',wait_for_motion=False)
        with patch('snowball.session.read_experience',return_value=({'records':[],'oversized':'x'*7000},{})):
            answer=s._automatic_experience()['automatic_experience']['answer']
        self.assertEqual(answer['status'],'unavailable')
        self.assertEqual(answer['reason_type'],'complete_envelope_overflow')

    def test_rejected_execution_does_not_delay_question_until_unrelated_motion(self):
        s=self.session;s.queue_next_experience('Old next decision?',wait_for_motion=True)
        s.evidence('compiled_plan_return',{'return_reason':'actual_start_body_path_guard'})
        self.assertIsNone(s._auto_pending)
        s.evidence('receipt',{'executed_actions':1,'tracking':{'status':'tracked'}})
        self.assertNotIn('automatic_experience',s._automatic_experience())

    def test_only_confirmed_same_scope_planning_statement_becomes_navigation(self):
        s=self.session; self.observation()
        record={'id':'rule','revision':3,'text':'Witnessed geometry. '*40,
                'statement_complete':True,'unknowns':['contact'],
                'applicability':{'changed_dependencies':[]}}
        arm='left'
        def failed_plan():
            s.evidence('planning_result',{'arm':arm,'status':'Fail','path_returned':False,
                'before_observation_id':s.current_observation['id'],
                'start_joint_angles_rad':[0]*6,'executed_actions':0})
            return s._automatic_experience()['automatic_experience']
        def confirm(index, retained, window=0, *, pointer=False, still_in_window=True):
            packet=s._auto_repeat['pointer'] if pointer else s._auto_packet
            digest=hashlib.sha256(json.dumps(packet,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
            delivery={
                'native_attempt_id':str(index),'native_session_id':'session','automatic_experience_sha256':digest,
                'input_sha256':str(index),'automatic_statement_in_context':str(retained),
                'automatic_context_window':window}
            if pointer:
                delivery['automatic_experience_repeat']={**s._auto_repeat['audit'],
                    'prior_input_still_in_native_window':still_in_window}
            s.note_automatic_delivery(policy_call_index=index,native_attempt_id=str(index),delivery=delivery)
        with patch('snowball.session.read_experience',side_effect=lambda *a,**k:({'records':[copy.deepcopy(record)]},[])):
            self.assertEqual(failed_plan()['answer']['records'],[record])
            confirm(1,1)
            self.assertEqual(failed_plan()['answer']['records'],[record])
            answer=s._auto_repeat['pointer']['answer']
            self.assertEqual(answer['status'],'already_delivered')
            self.assertEqual(answer['records'],[])
            self.assertEqual(answer['navigation'][0]['read']['ids'],['rule'])
            confirm(2,1,pointer=True)
            self.assertEqual(s._auto_last['policy_call_index'],1)
            failed_plan()
            self.assertEqual(s._auto_repeat['pointer']['answer']['status'],'already_delivered')
            confirm(3,1,window=1)
            self.assertEqual(failed_plan()['answer']['records'],[record])
            self.assertIsNone(s._auto_repeat)
            confirm(4,4,window=1)
            record['applicability']['changed_dependencies']=['execution']
            self.assertEqual(failed_plan()['answer']['records'],[record])
            self.assertIsNone(s._auto_repeat)
            confirm(5,5,window=1)
            s._automatic_observations['surface_inspection']='fresh'
            self.assertEqual(failed_plan()['answer']['records'],[record])
            self.assertIsNone(s._auto_repeat)
            confirm(6,6,window=1)
            s.evidence('grasp_offset_measurement',{'observation_id':s.current_observation['id']})
            self.assertEqual(failed_plan()['answer']['records'],[record])
            self.assertIsNone(s._auto_repeat)
            confirm(7,7,window=1)
            arm='right'
            self.assertEqual(failed_plan()['answer']['records'],[record])
            self.assertIsNone(s._auto_repeat)
            confirm(8,8,window=1)
            s.queue_next_experience('What was the original condition?',wait_for_motion=False)
            self.assertEqual(s._automatic_experience()['automatic_experience']['answer']['records'],[record])
            self.assertIsNone(s._auto_repeat)

if __name__=='__main__':unittest.main()
