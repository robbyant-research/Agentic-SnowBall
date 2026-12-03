"""Legacy success must remain discoverable without a retrospective outline."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from snowball import episodes
from snowball.memory import MemoryStore
from snowball.trace import RunTrace
from snowball.session import MemorySession
from snowball.preparation import episode_for_decision


class EpisodeSelectionTests(unittest.TestCase):
    def test_legacy_verdict_values_never_change_candidates_or_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);store=MemoryStore(root/'memory.sqlite')
            for name,moves in [('history_a',1),('history_b',1),('empty_interruption',0)]:
                trace=RunTrace(root/name,{})
                session=MemorySession(trace,store,task='build_tower',dependencies={})
                if moves:session.evidence('receipt',{'execution':'complete','executed_actions':moves})
                episodes.begin(session,{})
            # Simulate the extra legacy column, not a production migration.
            store.db.execute('ALTER TABLE episode_records ADD COLUMN official_success INTEGER')
            store.db.execute("UPDATE episode_records SET official_success=CASE run WHEN 'history_a' THEN 1 ELSE 0 END")
            before=episodes.read(store,task='build_tower',process_only=True,limit=3)
            self.assertEqual({r['id'] for r in before},{'history_a','history_b'})
            store.db.execute('UPDATE episode_records SET official_success=1-official_success')
            after=episodes.read(store,task='build_tower',process_only=True,limit=3)
            self.assertEqual(after,before)
            self.assertNotIn('official_success',json.dumps(after))
            self.assertEqual(episodes.read(store,ids=['empty_interruption'],process_only=True)[0]['id'],'empty_interruption')
            first=store.db.execute("SELECT chain_ref FROM episode_records WHERE run='history_a'").fetchone()[0]
            sequence=int(first.rsplit(':e',1)[1])
            self.assertFalse(episodes.read(store,ids=['history_a'],frontier={'history_a':sequence-1}))
            store.close()

    def test_default_projection_keeps_physical_conditions_and_no_raw_read_authority(self):
        episode={'id':'old_run','reviewed':False,'official_success':True,'different_public_contract':None,
            'contract_amendments':['old:clarification'],'qualification':'Unreviewed interpretation only',
            'stages':[{'summary':'Head grasp permitted the observed turn, with clearance checked',
                       'first_receipt':'old:r1','last_receipt':'old:r2',
                       'conditions':{'grasp':'flat head only'},'unknowns':['Other grips untested']}],
            'trace_entry':{'first_receipt':'old:r1','result':'old:outcome'},
            'restart':{'independent_trial':False,'mode':'restored','source_run':'long/path'},
            'role_costs':{'manager':{'cli_invocations':50}}}
        saved=copy.deepcopy(episode);projected=episode_for_decision(episode)
        self.assertEqual(episode,saved)
        for key in ('summary','conditions','unknowns'):
            self.assertEqual(projected['stages'][0][key],episode['stages'][0][key])
        self.assertEqual(projected['read'],{'level':'episode','ids':['old_run']})
        self.assertNotIn('trace_entry',projected);self.assertNotIn('first_receipt',projected['stages'][0])
        self.assertEqual(projected['restart'],{'independent_trial':False,'mode':'restored'})
        self.assertNotIn('official_success',projected)
        for key in ('reviewed','different_public_contract','contract_amendments','qualification'):
            self.assertEqual(projected[key],episode[key])
