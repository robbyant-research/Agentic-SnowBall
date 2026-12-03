"""Local graph validation, deterministic ordering and pre-write rejection."""
import copy,json,unittest,uuid
from unittest.mock import patch
from snowball.manager import _local_publication_graph
import test_promotion as p

class LocalGraphTests(unittest.TestCase):
    def op(self,local,refs=()):return {'op':'add','local':local,'refs':list(refs)}
    def ref(self,local,relation='related',type='knowledge'):return {'type':type,'local':local,'relation':relation,'reason':'Navigation only.'}
    def test_forward_dependencies_stable_and_existing_order_preserved(self):
        ops=[self.op('k1',[self.ref('k3')]),self.op('k2'),self.op('k3')]
        ordered,errors=_local_publication_graph({'knowledge_ops':ops})
        self.assertFalse(errors);self.assertEqual([x['local'] for x in ordered['knowledge_ops']],['k2','k3','k1'])
        self.assertEqual(ops[0]['refs'][0]['local'],'k3')
    def test_all_missing_duplicate_and_cycle_components_reported(self):
        ops=[self.op('k1',[self.ref('k2'),self.ref('k999')]),self.op('k2',[self.ref('k1')]),
             self.op('k3',[self.ref('k3')]),self.op('k4'),self.op('k4')]
        ordered,errors=_local_publication_graph({'knowledge_ops':ops},path='groups[0]')
        self.assertIsNone(ordered);self.assertEqual(sum(e['kind']=='cycle' for e in errors),2)
        self.assertEqual(sum(e['kind']=='duplicate' for e in errors),2)
        missing=next(e for e in errors if e['kind']=='missing');self.assertEqual(missing['path'],'groups[0].knowledge_ops[0].refs[1]')
        cycle=next(e for e in errors if e['kind']=='cycle' and 'k1' in e['members'])
        self.assertEqual(cycle['cycle'],['k1','k2','k1']);self.assertEqual([e['relation'] for e in cycle['edges']],['related','related'])
    def test_knowledge_links_cannot_be_physical_support(self):
        _,errors=_local_publication_graph({'knowledge_ops':[self.op('k1'),self.op('k2',[self.ref('k1','support')])]})
        self.assertTrue(any(e['kind']=='invalid_relation' for e in errors))
    def test_existing_reference_version_order_cannot_silently_rebind(self):
        ops=[{'op':'append_refs','id':'existing','refs':[self.ref('k1')]},
             self.op('k1',[{'type':'knowledge','id':'existing','relation':'related','reason':'Original known version.'}])]
        _,errors=_local_publication_graph({'knowledge_ops':ops});self.assertTrue(errors)
        edges=next(e['edges'] for e in errors if e['kind']=='cycle')
        self.assertIn('existing_version_order',[e['relation'] for e in edges])
    def test_explicit_null_local_is_classified(self):
        _,errors=_local_publication_graph({'knowledge_ops':[self.op('k1',[self.ref(None)])]})
        self.assertEqual(errors[0]['kind'],'ambiguous')

    def test_long_batch_does_not_recurse(self):
        ops=[self.op('k'+str(i),[self.ref('k'+str(i+1))] if i<1200 else []) for i in range(1,1201)]
        ordered,errors=_local_publication_graph({'knowledge_ops':ops})
        self.assertFalse(errors);self.assertEqual(ordered['knowledge_ops'][0]['local'],'k1200')

class LocalGraphPublication(unittest.TestCase):
    setUp=p.PromotionTests.setUp
    tearDown=p.PromotionTests.tearDown
    observation=p.PromotionTests.observation
    attach=p.PromotionTests.attach
    manager=p.PromotionTests.manager
    case_patch=p.PromotionTests.case_patch
    op=p.PromotionTests.op
    def group(self):
        case={'type':'case','local':'c1','relation':'support','reason':'Only the scoped hypothesis.'}
        nav={'type':'knowledge','local':'k2','relation':'related','reason':'Navigation only.'}
        return {'memory_patch':[self.case_patch()],'knowledge_ops':[
            self.op([case,nav],local='k1',question='Conditional child relation?'),
            self.op([case],local='k2',question='Conditional source relation?')]}
    def submit(self,m,g):return m._publish_groups({'expected_version':m.version,'answer':'Limited hypotheses only','groups':[g]})
    def test_forward_commit_equals_manually_sorted_authority_rows(self):
        rows=[]
        for manual in [False,True]:
            if manual:self.tearDown();self.setUp()
            m=self.manager();m.allowed={self.post['id']};g=self.group()
            if manual:g['knowledge_ops'].reverse()
            sequence=iter(uuid.UUID(int=i) for i in range(1,30))
            with patch('uuid.uuid4',side_effect=lambda:next(sequence)):result,done=self.submit(m,g)
            self.assertTrue(done,result);self.assertEqual(result['status'],'PASS',result)
            rows.append({name:[tuple(row) for row in self.store.db.execute('SELECT * FROM '+name+' ORDER BY revision')]
                for name in ['claims','reusable_knowledge']})
        self.assertEqual(rows[0],rows[1])
    def test_unhashable_identifiers_are_typed_before_ownership_scan(self):
        m=self.manager();m.allowed={self.post['id']};g=json.loads(json.dumps(self.group()))
        g['memory_patch'][0]['local']=['c1']
        g['knowledge_ops'][0]['refs'][0]['id']=['bad-id']
        before=self.store.revision
        result,done=self.submit(m,g)
        self.assertFalse(done);self.assertEqual(self.store.revision,before)
        issue=result['issues'][0];self.assertEqual(issue['code'],'invalid_identifier_type')
        self.assertEqual({e['path'] for e in issue['reference_errors']},
            {'groups[0].memory_patch[0].local','groups[0].knowledge_ops[0].refs[0].id'})

    def test_cycle_rejected_before_case_or_knowledge_write(self):
        m=self.manager();m.allowed={self.post['id']};g=self.group()
        g['knowledge_ops'][1]['refs'].append({'type':'knowledge','local':'k1','relation':'related','reason':'Navigation only.'})
        before=self.store.revision
        with patch('snowball.library.publish_knowledge',side_effect=AssertionError('No write path may run')):
            result,done=self.submit(m,g)
        self.assertFalse(done);self.assertEqual(self.store.revision,before)
        self.assertEqual(self.store.db.execute('select count(*) from reusable_knowledge').fetchone()[0],0)
        self.assertEqual(result['issues'][0]['code'],'local_reference_errors')
        self.assertEqual(result['issues'][0]['reference_errors'][0]['cycle'],['k1','k2','k1'])

if __name__=='__main__':unittest.main()
