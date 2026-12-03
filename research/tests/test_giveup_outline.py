"""A failure ending carries the same optional unreviewed process navigation."""
import json,unittest
from pathlib import Path
from snowball import episodes
from snowball.terminal import archive
import test_terminal as f

class GiveupOutline(unittest.TestCase):
    setUp=f.TerminalTests.setUp
    tearDown=f.TerminalTests.tearDown
    receipt=f.TerminalTests.receipt
    def test_optional_outline_preserves_failure_conditions_and_unknowns(self):
        r=self.receipt();outline=[{'summary':'Observed failed support transfer and retreat',
            'first_receipt':r['id'],'last_receipt':r['id'],
            'conditions':{'grasp':'rim pinch','feedback':'release did not establish support'},
            'unknowns':['Peg entry was not established.']}]
        self.receipt('give_up',{'reason':'Unresolved transfer','episode_outline':outline},True)
        result=archive(self.session,{},env_steps=4,env_limit=100)
        card=episodes.read(self.store,ids=[self.session.episode])[0]
        self.assertEqual(result['execution_termination'],'primary_give_up')
        self.assertEqual(card['stages'],outline);self.assertFalse(card['reviewed'])
        self.assertEqual(self.store.revision,0)
    def test_no_outline_matches_rc1_bytes(self):
        self.receipt('give_up',{'reason':'Unsupported transfer','hindsight':'Need stronger observed support.'},True)
        result=archive(self.session,{},env_steps=3,env_limit=100)
        stages=json.loads(self.store.db.execute("select payload from evidence where kind='episode_outline' order by sequence desc limit 1").fetchone()[0])['stages']
        encoded=json.dumps({'archive':result,'stages':stages},ensure_ascii=False,separators=(',',':'))+'\n'
        self.assertEqual(encoded,(Path(__file__).parent/'fixtures/giveup_empty_archive_rc1.json').read_text())
if __name__=='__main__':unittest.main()
