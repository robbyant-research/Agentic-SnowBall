"""Growth preserves scope, historical fallback, exact ranking and rollback."""
import importlib.util
import json
from pathlib import Path
import random
import tempfile
import unittest
import test_promotion as promotion

from snowball import library
from snowball.embeddings import EmbeddingError,VectorIndex
from snowball.memory import MemoryStore
from test_vector_index import Encoder
from archive_fixtures import ARCHIVED_WORKSPACES, archived_source


def parent_library():
    root=ARCHIVED_WORKSPACES/'v4-runtime44-terminal-efficient-20261104-r3/research'
    p=archived_source(root,'library.py')
    spec=importlib.util.spec_from_file_location('snowball._growth_parent_library',p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


class GrowthTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.store=MemoryStore(self.root/'memory.sqlite');library.initialize(self.store)
    def tearDown(self):self.store.close();self.tmp.cleanup()
    def add(self,identifier,refs=None,**kw):
        values={'domain':'external','family':'contact_response','question':'rotation clearance '+identifier,
            'text':'Rotation clearance remains conditional.','conditions':'{}','params':'[]','dependencies':'{}',
            'strength':'configuration','use_hint':'Check the actual feedback.','unknowns':'[]','status':'active',**kw}
        c=self.store.db.execute('INSERT INTO reusable_knowledge(id,domain,family,question,text,conditions,params,'
            'dependencies,strength,use_hint,unknowns,refs,status) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
            (identifier,*(values[k] for k in ('domain','family','question','text','conditions','params','dependencies',
                'strength','use_hint','unknowns')),json.dumps(refs or []),values['status']))
        return {'type':'knowledge','id':identifier,'revision':c.lastrowid,'relation':'related','reason':'Graph fixture.'}
    def row(self,ref):return self.store.db.execute('SELECT * FROM reusable_knowledge WHERE revision=?',(ref['revision'],)).fetchone()
    def visible(self,ref,**kw):return library.knowledge_visible(self.store,self.row(ref),0,100000,{},**kw)

    def test_deep_chain_and_shared_graph_have_no_recursion_or_exponential_queries(self):
        ref=self.add('chain0')
        for n in range(1,1501):ref=self.add('chain'+str(n),[ref])
        self.assertTrue(self.visible(ref))
        prior=[self.add('a0'),self.add('b0')]
        for n in range(1,13):prior=[self.add('a'+str(n),prior),self.add('b'+str(n),prior)]
        count=[];self.store.db.set_trace_callback(count.append)
        self.assertTrue(self.visible(prior[-1]))
        self.store.db.set_trace_callback(None)
        self.assertLessEqual(len(count),30)

    def test_cycle_missing_source_and_explicit_ancestor_reject(self):
        a=self.add('a');b=self.add('b',[a])
        self.store.db.execute('UPDATE reusable_knowledge SET refs=? WHERE revision=?',(json.dumps([b]),a['revision']))
        self.assertFalse(self.visible(a));self.assertFalse(self.visible(b))
        c=self.add('missing',[{'type':'knowledge','id':'absent','revision':999,'relation':'related'}])
        self.assertFalse(self.visible(c))
        leaf=self.add('leaf');top=self.add('top',[leaf])
        self.assertFalse(self.visible(top,seen={(leaf['id'],leaf['revision'])}))

    def test_graph_results_match_parent_and_do_not_cache_across_source_changes(self):
        parent=parent_library()
        rng=random.Random(42);refs=[]
        for n in range(35):refs.append(self.add('g'+str(n),rng.sample(refs,min(len(refs),rng.randrange(3)))))
        for ref in refs:
            self.assertEqual(self.visible(ref),parent.knowledge_visible(self.store,self.row(ref),0,100000,{}))
        for n in range(10):
            child=refs[n];row=self.row(refs[-n-1])
            self.store.db.execute('UPDATE reusable_knowledge SET refs=? WHERE revision=?',(json.dumps([child]),row['revision']))
        for ref in refs:
            self.assertEqual(self.visible(ref),parent.knowledge_visible(self.store,self.row(ref),0,100000,{}))
        future=self.add('future');ref=self.add('root',[future])
        self.assertTrue(library.knowledge_visible(self.store,self.row(ref),0,future['revision'],{}))
        self.assertFalse(library.knowledge_visible(self.store,self.row(ref),0,future['revision']-1,{}))
        self.assertTrue(library.knowledge_visible(self.store,self.row(ref),0,future['revision']-1,{},
            snapshot={'knowledge':{future['id']:future['revision']}}))

    def test_latest_visible_revision_fallback_retirement_and_route_changes_match_parent(self):
        parent=parent_library()
        old=self.add('same',family='retention_release')
        future=self.add('future')
        new=self.add('same',[future],family='contact_response')
        for at in [old['revision'],future['revision']-1,new['revision']]:
            for family in [None,'retention_release','contact_response']:
                args={'at':at,'case_at':0,'frontier':{},'family':family}
                actual=library.visible_knowledge(self.store,**args)
                expected=parent.visible_knowledge(self.store,**args)
                self.assertEqual([(r['id'],r['revision']) for r in actual],[(r['id'],r['revision']) for r in expected])
        retired=self.add('same',status='retired')
        self.assertNotIn('same',[r['id'] for r in library.visible_knowledge(self.store,frontier={})])
        exact=library.visible_knowledge(self.store,ids=['same'],frontier={})
        self.assertEqual(exact[0]['revision'],retired['revision'])

    def test_fts_one_revision_is_incremental_and_rollback_rebuilds_exact_corpus(self):
        parent=parent_library()
        for n in range(100):self.add('k'+str(n))
        def rows():return library.visible_knowledge(self.store,frontier={})
        def rank(m,corpus):return [(r['id'],r['revision']) for r in m.lexical_knowledge(self.store,corpus,
            'rotation clearance',context={},dependencies={})]
        baseline=rank(library,rows());self.store.db.commit()
        self.add('k1',text='A revised rotation clearance relation.')
        count=[];self.store.db.set_trace_callback(count.append)
        actual=rank(library,rows());self.store.db.set_trace_callback(None)
        outer=[s for s in count if not s.startswith('--')]
        self.assertEqual(sum(s.startswith('INSERT INTO temp.reusable_search(') for s in outer),1)
        self.assertEqual(sum(s.startswith('DELETE FROM temp.reusable_search') for s in outer),1)
        self.assertEqual(actual,rank(parent,rows()))
        self.store.db.rollback()
        self.assertEqual(rank(library,rows()),baseline)
        subset=rows()[::3]
        self.assertEqual(rank(library,subset),rank(parent,subset))
        self.assertEqual(rank(library,rows()),rank(parent,rows()))

    def test_archive_only_indexes_missing_revisions_and_keeps_existing_labels(self):
        with self.store.db:
            self.store.db.execute('INSERT INTO claims VALUES(1,?,?,?,?,?,?,?,?,?)',
                ('c','body','geometry','A local observation.','{}','{}','hypothesis','provisional',None))
            self.store.db.execute('INSERT INTO claim_reading VALUES(?,?,?)',(1,'intrinsic_candidate','world'))
        first=library.organize_archive(self.store)
        self.store.db.execute("UPDATE case_navigation SET roles=? WHERE revision=1",('{"object":"retained explicit label"}',))
        count=[];self.store.db.set_trace_callback(count.append)
        second=library.organize_archive(self.store);self.store.db.set_trace_callback(None)
        self.assertEqual(first,second)
        self.assertFalse(any(s.startswith('INSERT INTO case_navigation') for s in count))
        self.assertEqual(json.loads(self.store.db.execute('SELECT roles FROM case_navigation').fetchone()[0])['object'],'retained explicit label')


class VectorGrowthTests(unittest.TestCase):
    def test_bulk_cache_reads_keep_immutability_and_detect_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            index=VectorIndex(Path(tmp)/'vectors.sqlite',line_id='growth',profile='rgb_only',encoder=Encoder())
            try:
                docs={(str(i),i):'rotate '+str(i) for i in range(805)}
                first,_=index.rank('rotate',docs,schema='fixed')
                count=[];index.db.set_trace_callback(count.append)
                second,stats=index.rank('rotate',docs,schema='fixed');index.db.set_trace_callback(None)
                self.assertEqual(first,second);self.assertEqual(stats['encoded_texts'],0)
                self.assertLessEqual(sum(s.startswith('SELECT') for s in count),6)
                with self.assertRaisesRegex(EmbeddingError,'Immutable document'):
                    index.rank('rotate',{**docs,('0',0):'release changed'},schema='fixed')
                with index.db:index.db.execute('UPDATE retrieval_vectors SET vector=? WHERE digest=(SELECT digest FROM retrieval_vectors LIMIT 1)',(bytes(8),))
                with self.assertRaisesRegex(EmbeddingError,'Corrupt derived vector'):
                    index.rank('rotate',docs,schema='fixed')
            finally:index.close()


class ExactCaseGrowthTests(unittest.TestCase):
    setUp=promotion.PromotionTests.setUp
    tearDown=promotion.PromotionTests.tearDown
    observation=promotion.PromotionTests.observation
    add_body_case=promotion.PromotionTests.add_body_case

    def test_exact_case_read_matches_parent_without_fetching_the_latest_corpus(self):
        selected=self.add_body_case();self.add_body_case(text='An unrelated local relation.')
        root=ARCHIVED_WORKSPACES/'v4-runtime44-terminal-efficient-20261104-r3/research'
        parent=archived_source(root,'memory.py')
        spec=importlib.util.spec_from_file_location('snowball._growth_parent_memory',parent)
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        args={'context':{},'dependencies':self.deps,'episode':self.session.episode,
            'claim_refs':[{'id':selected['claim_id'],'revision':selected['revision']}],
            'evidence_cutoff':self.session.source_frontier()}
        expected=old.MemoryStore.read(self.store,'',**args)
        calls=[];self.store.db.set_trace_callback(calls.append)
        actual=self.store.read('',**args);self.store.db.set_trace_callback(None)
        self.assertEqual(actual,expected)
        self.assertFalse(any('GROUP BY id' in q for q in calls))


if __name__=='__main__':unittest.main()
