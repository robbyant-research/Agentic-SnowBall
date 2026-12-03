"""Bulk projection must equal the provenance authority across revisions/frontiers."""
import json,tempfile,unittest
from pathlib import Path
from snowball import library
from snowball.memory import MemoryStore
from snowball.trace import RunTrace

class BulkVisibility(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.store=MemoryStore(Path(self.temp.name)/'m.sqlite');library.initialize(self.store)
        trace=RunTrace(Path(self.temp.name)/'run',{})
        self.sources=[]
        for n in range(2):
            r=trace.event('observation',{'state':{}});self.store.register(r,{'state':{}});self.sources.append(r)
        a,b=[r['id'] for r in self.sources]
        for revision,op,links in [(1,'new',[a]),(2,'reinforce',[b]),(3,'counterexample',[b]),(4,'revise',[a])]:
            self.store.db.execute('INSERT INTO claims VALUES(?,?,?,?,?,?,?,?,?,?)',
                (revision,'case','body','geometry','Scoped structural fixture.','{}','{}','hypothesis','provisional',None))
            patch={'op':op,'text':'Historical counterexample.','evidence':links}
            self.store.db.execute('INSERT INTO decisions VALUES(?,?,?,?,?)',(revision,json.dumps(patch),1,'fixture',revision))
            for source in links:self.store.db.execute('INSERT INTO claim_evidence VALUES(?,?)',(revision,source))
        self.store.db.commit()
    def tearDown(self):self.store.close();self.temp.cleanup()
    def assert_equal(self,at,frontier,snapshot=None):
        read=library._VisibilityRead(self.store,at,frontier,snapshot,1000)
        for revision in range(1,5):
            self.assertEqual(read.case_visible(revision),library.case_visible(self.store,revision,at,frontier,snapshot),
                (at,frontier,snapshot,revision))
    def test_delta_revise_keeps_historical_negative_and_snapshot_cutoffs(self):
        run='run'
        for cutoff in [-1,*[r['sequence'] for r in self.sources]]:
            for at in range(5):
                self.assert_equal(at,{run:cutoff});self.assert_equal(at,{run:cutoff},{'cases':{'case':4}})
        self.assert_equal(4,None)
        read=library._VisibilityRead(self.store,4,{run:self.sources[0]['sequence']},None,1000)
        self.assertFalse(read.case_visible(4),'revise must not erase hidden historical counterexample')
    def test_missing_negative_source_cannot_become_visible(self):
        self.store.db.execute('UPDATE decisions SET patch=? WHERE revision=3',
            (json.dumps({'op':'counterexample','text':'Missing source.','evidence':['does_not_exist']}),));self.store.db.commit()
        self.assert_equal(4,None)
        self.assertFalse(library._VisibilityRead(self.store,4,None,None,1000).case_visible(4))
    def knowledge(self,identifier,refs):
        c=self.store.db.execute('INSERT INTO reusable_knowledge(id,domain,family,question,text,conditions,params,dependencies,strength,use_hint,unknowns,refs,status) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
            (identifier,'body','geometry','Question?','Limited fixture.','{}','[]','{}','hypothesis','Check actual conditions.','[]',json.dumps(refs),'active'))
        return c.lastrowid
    def test_bulk_and_authority_match_cycles_cutoffs_and_no_cross_query_cache(self):
        ref=lambda id,rev:{'type':'knowledge','id':id,'revision':rev,'relation':'related','reason':'Navigation.'}
        self.knowledge('cycle_a',[ref('cycle_b',2)]);self.knowledge('cycle_b',[ref('cycle_a',1)])
        for n in range(130):self.knowledge('k'+str(n),[{'type':'case','id':'case','revision':1,'relation':'support','reason':'Fixture.'}])
        self.store.db.commit()
        for at,cutoff in [(132,-1),(132,self.sources[-1]['sequence']),(1,self.sources[-1]['sequence'])]:
            frontier={'run':cutoff}
            kwargs=dict(at=at,case_at=4,frontier=frontier)
            bulk=library.visible_knowledge(self.store,**kwargs)
            ids=[r[0] for r in self.store.db.execute('SELECT DISTINCT id FROM reusable_knowledge WHERE revision<=?',(at,))]
            authority=[library.latest_knowledge(self.store,id,4,at,frontier) for id in ids]
            self.assertEqual([(r['id'],r['revision']) for r in bulk],[(r['id'],r['revision']) for r in authority if r is not None])
        before=library.visible_knowledge(self.store,at=132,case_at=4,frontier=None)
        with self.store.db:self.store.db.execute("UPDATE reusable_knowledge SET status='retired' WHERE id='k0'")
        after=library.visible_knowledge(self.store,at=132,case_at=4,frontier=None)
        self.assertEqual(len(after),len(before)-1)

if __name__=='__main__':unittest.main()
