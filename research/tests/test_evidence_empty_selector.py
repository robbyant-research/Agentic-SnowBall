"""Empty native selector placeholders do not change exact evidence reads."""
import copy,unittest
from unittest.mock import patch
import test_evidence_budget as fixtures

class EmptySelector(unittest.TestCase):
    setUp=fixtures.EvidenceBudgetTests.setUp
    tearDown=fixtures.EvidenceBudgetTests.tearDown
    observation=fixtures.EvidenceBudgetTests.observation
    manager=fixtures.EvidenceBudgetTests.manager
    state=fixtures.EvidenceBudgetTests.state

    def test_empty_ids_matches_explicit_group_result_and_admission(self):
        measurement=self.session.evidence('surface_inspection',{'before_observation_id':self.post['id']})
        for groups in ({'receipts':[self.receipt['id']]},{'measurements':[measurement['id']]},
                       {'receipts':[self.receipt['id']],'measurements':[measurement['id']]}):
            a=self.manager();b=self.manager();args={**groups,'body':'ee','cameras':[]};empty={**args,'ids':[]};saved=copy.deepcopy(empty)
            ra,pa=a._evidence(args);rb,pb=b._evidence(empty)
            self.assertEqual((ra,pa),(rb,pb));self.assertEqual(empty,saved)
            self.assertEqual(self.state(a),self.state(b));self.assertFalse(b.allowed)
            a._admit(ra);b._admit(rb);self.assertEqual(self.state(a),self.state(b))

    def test_native_padding_preserves_receipt_and_direct_reads(self):
        for selector, identity in [('receipts', self.receipt['id']), ('ids', self.post['id'])]:
            with self.subTest(selector=selector):
                ordinary = self.manager()
                native = self.manager()
                requested = {selector: [identity], 'cameras': [], 'body': 'ee'}
                padded = {'ids': [], 'receipts': [], 'measurements': [], 'continuation': '', **requested}
                original = copy.deepcopy(padded)
                ordinary_result, ordinary_media = ordinary._evidence(requested)
                native_result, native_media = native._evidence(padded)
                self.assertEqual((ordinary_result, ordinary_media), (native_result, native_media))
                self.assertEqual(native_media, [])
                self.assertEqual(padded, original)
                self.assertEqual(self.state(ordinary), self.state(native))
                ordinary._admit(ordinary_result)
                native._admit(native_result)
                self.assertEqual(self.state(ordinary), self.state(native))

    def test_nonempty_conflicts_and_all_empty_and_continuations_still_reject(self):
        m=self.manager();before=self.state(m)
        for args in ({'ids':[self.post['id']],'receipts':[self.receipt['id']]},
                     {'ids':[],'receipts':[]}, {'ids':[],'measurements':[]},
                     {'ids':None,'receipts':[self.receipt['id']]},
                     {'ids':[self.post['id']], 'receipts':[self.receipt['id']], 'continuation':''},
                     {'receipts':[self.receipt['id']], 'continuation':None},
                     {'receipts':[self.receipt['id']], 'continuation':'not_a_token'},
                     {'receipts':[self.receipt['id']], 'continuation':'', 'extra':[]},
                     {'ids':[],'receipts':[],'measurements':[],'continuation':''},
                     {'ids':[],'continuation':'not_a_token'}):
            with self.assertRaises(ValueError):m._evidence(args)
            self.assertEqual(self.state(m),before)

    def test_unknown_future_and_prepare_tail_still_reject_without_read(self):
        m=self.manager();before=self.state(m)
        future=self.session.evidence('surface_inspection',{'before_observation_id':self.post['id']})
        for source in ('unregistered',future['id']):
            with self.assertRaises(ValueError):m._evidence({'ids':[],'measurements':[source],'body':'ee'})
            self.assertEqual(self.state(m),before)
        m.frontier=self.session.source_frontier();m.purpose='prepare'
        with self.assertRaises(ValueError):m._evidence({'ids':[],'measurements':[future['id']],'body':'ee'})
        self.assertEqual(self.state(m),before)

    def test_partial_packed_group_preserves_identical_remaining_selectors(self):
        rec2=self.session.evidence('receipt',{'before_observation':self.post['id'],'executed_actions':1})
        self.observation(after_receipt=rec2['id'])
        measurement=self.session.evidence('surface_inspection',{'before_observation_id':self.post['id']})
        args={'receipts':[self.receipt['id'],rec2['id']],'measurements':[measurement['id']],'body':'ee'}
        results=[]
        for request in (args,{**args,'ids':[]}):
            m=self.manager();old=m._record
            def render(source,**kw):
                r=old(source,**kw)
                if r['kind']=='receipt':r['padding']='r'*7000
                if r['kind']=='surface_inspection':r['padding']='m'*10000
                return r
            with patch.object(m,'_record',side_effect=render):results.append(m._evidence(request))
            self.assertFalse(m.allowed)
        self.assertEqual(results[0],results[1])
        self.assertEqual(results[1][0]['remaining_selectors'],{'measurements':[measurement['id']],'cameras':[],'body':'ee'})
