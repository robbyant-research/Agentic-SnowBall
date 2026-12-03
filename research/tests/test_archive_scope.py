"""Receipt replay permits history reads only inside the frozen receiving scope."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from snowball.experience.archive_scope import load_receiving_scope
from snowball.experience.source_archive import SourceArchive


class ArchiveScopeTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.pins = {'body': 'a' * 64, 'cameras': 'b' * 64, 'depth': 'c' * 64,
                     'planner': 'd' * 64, 'execution': 'e' * 64}
        self.receiving = {**self.pins, 'execution': 'f' * 64}
        self.contract = '1' * 64
        self.archive = {'task': 'fixture_task', 'contract': self.contract, 'static_pins': self.pins}

    def write_proof(self, **updates):
        proof = {'task': self.archive['task'], 'public_task_contract': self.contract,
                 'historical': {'pins': self.pins}, 'receiving': {'pins': self.receiving},
                 'scoring_enabled': False, 'new_model_calls': 0, 'proposal_controls': 0,
                 'public_prefix_controls': 12, 'compared_boundaries': 2,
                 'all_body_comparison_boundaries_passed': True,
                 'configuration_delta': {'runtime_parameter_fields_differing': []},
                 'candidate_source_manifest_sha256': '3' * 64, 'public_receipts_sha256': '4' * 64,
                 'admission_sha256': '2' * 64, **updates}
        raw = json.dumps(proof).encode()
        path = self.root/'replay.json'
        path.write_bytes(raw)
        return [{'path': path.name, 'sha256': sha256(raw).hexdigest()}]

    def test_matches_only_the_certified_receiving_execution_and_contract(self):
        scope = load_receiving_scope(self.root, self.write_proof(), self.archive, process_score=False)
        source = SourceArchive(self.archive, '3' * 64, 'chronological', 'full', scope)
        from unittest.mock import patch

        db = SimpleNamespace(execute=lambda *args: SimpleNamespace(fetchone=lambda: None))
        session = SimpleNamespace(context={'task': self.archive['task']}, dependencies=dict(self.receiving),
                                  perception=SimpleNamespace(depth=True), store=SimpleNamespace(db=db), episode='next')
        with patch('snowball.experience.source_archive.current_contract', return_value=self.contract), \
                patch('snowball.experience.source_archive.amendment_cards', return_value=[]):
            self.assertEqual(source.current_scope(session), self.contract)
            self.assertEqual(source.scope_provenance()['historical_read_scope']['historical_execution'],
                             self.pins['execution'])
            for key in ('execution', 'depth'):
                session.dependencies[key] = '0' * 64
                with self.assertRaises(ValueError):
                    source.current_scope(session)
                session.dependencies[key] = self.receiving[key]

    def test_rejects_a_different_task_parameter_score_or_unverified_replay(self):
        for updates in ({'task': 'ordinary'}, {'public_task_contract': '8' * 64},
                        {'all_body_comparison_boundaries_passed': False},
                        {'configuration_delta': {'runtime_parameter_fields_differing': ['control_hz']}},
                        {'receiving': {'pins': {**self.receiving, 'planner': '0' * 64}}}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                load_receiving_scope(self.root, self.write_proof(**updates), self.archive, process_score=False)
        with self.assertRaises(ValueError):
            load_receiving_scope(self.root, self.write_proof(), self.archive, process_score='score')
        references = self.write_proof()
        (self.root/'replay.json').write_bytes(b'{}')
        with self.assertRaises(ValueError):
            load_receiving_scope(self.root, references, self.archive, process_score=False)
