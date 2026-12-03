import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from snowball.library import lineage_roots

class RecordedRestartLineage(unittest.TestCase):
    def test_recorded_schema_checks_recovery_and_does_not_mutate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); db=sqlite3.connect(':memory:');db.row_factory=sqlite3.Row
            db.execute('CREATE TABLE evidence(run TEXT,path TEXT)')
            original=root/'original';original.mkdir();(original/'manifest.json').write_text('{}')
            extra=root/'extra';extra.mkdir()
            db.execute('INSERT INTO evidence VALUES(?,?)',('extra',str(extra/'events/e1.json')))
            recovery=root/'RECOVERY.json'
            record={'prior_attempt':str(original),'global_episode':3,'prior_steps':0,'layout':43,
                    'action_replay':False,'responses_replay':False}
            restart={'previous_run':str(original),'previous_global_episode':3,'prior_step_count':0,
                'layout':43,'allowance_rule':'fresh_full_allowance','recovery_record':str(recovery)}
            (extra/'manifest.json').write_text(json.dumps({'infrastructure_restart':restart}))
            recovery.write_text(json.dumps(record));before=recovery.read_bytes()
            self.assertEqual(lineage_roots(SimpleNamespace(db=db),['extra']),{'original'})
            self.assertEqual(recovery.read_bytes(),before)
            for key,bad in [('prior_attempt','wrong'),('global_episode',4),('prior_steps',1),
                            ('layout',2),('action_replay',True),('responses_replay',True)]:
                with self.subTest(key=key):
                    recovery.write_text(json.dumps({**record,key:bad}))
                    with self.assertRaises(ValueError):lineage_roots(SimpleNamespace(db=db),['extra'])
            db.close()
