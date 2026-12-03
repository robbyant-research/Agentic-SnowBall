"""Fault injection across public learning, private reporting and recovery state."""
import json
from pathlib import Path
import unittest

import test_terminal as fixtures
from snowball.budget import CallBudget
from snowball.memory import MemoryStore
from snowball.terminal import archive, consolidate, finalize


class TerminalRecoveryIntegrityTests(unittest.TestCase):
    setUp = fixtures.TerminalTests.setUp
    tearDown = fixtures.TerminalTests.tearDown
    receipt = fixtures.TerminalTests.receipt

    def stop(self):
        self.receipt('finish_task', {'conclusion': 'public claim', 'uncertainty': 'unobserved internals'}, True)

    def evaluate(self):
        self.assertTrue((self.trace.root / 'terminal_consolidation.json').exists())
        return {'official_success': False, 'native_terminal_observed': False}

    def test_private_reporter_runs_after_public_transaction(self):
        self.stop()
        self.manager.turns.append(('publish_materials', {'expected_version': 1, 'answer': 'Bounded public review.'}))
        public, private = finalize(self.session, {}, env_steps=3, env_limit=100, evaluate=self.evaluate)
        self.assertEqual(public['status'], 'PASS')
        self.assertEqual(public['terminal_consolidation']['status'], 'PASS')
        self.assertFalse(private['official_success'])
        self.assertNotIn('official_success', json.dumps(self.manager.inputs[-1]))

    def test_operator_stop_is_not_a_successful_queue_boundary(self):
        self.stop()
        (self.trace.root / 'STOP').write_text('operator stop\n')
        public, _ = finalize(self.session, {}, env_steps=3, env_limit=100,
                             evaluate=lambda: {'official_success': False})
        self.assertEqual(public['status'], 'NEEDS_WORK')
        self.assertTrue(public['diagnostic_stop'])
        self.assertEqual(len(self.manager.inputs), 1)
        from main_experiment import validate_closed
        with self.assertRaises(ValueError):
            validate_closed(public, 0, 0, {'primary': 100, 'manager': 100})
        public.update(status='PASS', terminal_consolidation_protocol='actor_end_public_v1')
        with self.assertRaisesRegex(ValueError, 'operator stop'):
            validate_closed(public, 0, 0, {'primary': 100, 'manager': 100})

    def test_learning_failure_is_not_saved_as_success_and_reporting_can_still_finish(self):
        self.stop()  # No scripted response: the learning transport raises IndexError.
        public, private = finalize(self.session, {}, env_steps=3, env_limit=100,
                                  evaluate=lambda: {'official_success': False})
        self.assertEqual(public['status'], 'NEEDS_WORK')
        self.assertEqual(public['terminal_error_type'], 'IndexError')
        self.assertEqual(public['terminal_consolidation']['status'], 'INTERRUPTED')
        self.assertFalse(private['official_success'])
        self.assertFalse((self.trace.root / 'terminal_consolidation.json').exists())

    def test_two_failures_keep_the_original_learning_error(self):
        self.stop()

        def failed_reporting():
            raise ValueError('synthetic private reporter failure')

        public, private = finalize(self.session, {}, env_steps=3, env_limit=100, evaluate=failed_reporting)
        self.assertEqual(public['status'], 'NEEDS_WORK')
        self.assertEqual(public['terminal_error_type'], 'IndexError')
        self.assertEqual(public['evaluation_error_type'], 'ValueError')
        self.assertEqual(public['error_type'], 'IndexError')
        self.assertIsNone(private)

    def test_completed_file_cannot_certify_a_rolled_back_database(self):
        self.stop()
        archive(self.session, {}, env_steps=3, env_limit=100)
        before = Path(self.temp.name) / 'before_learning.sqlite'
        self.store.freeze(before)
        # A valid atomic empty group still has a durable publication commit.
        self.manager.turns.append(('publish_materials', {'expected_version': 1,
            'answer': 'Explicit bounded review.', 'groups': [{}]}))
        consolidate(self.session)
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM publication_groups').fetchone()[0], 1)
        self.store.close()
        self.store, _ = MemoryStore.fork_snapshot(before, Path(self.temp.name) / 'rolled_back.sqlite')
        self.session.store = self.store
        count = len(self.manager.inputs)
        with self.assertRaisesRegex(RuntimeError, 'database/ledger mismatch'):
            consolidate(self.session)
        self.assertEqual(len(self.manager.inputs), count)

    def test_completed_file_cannot_move_to_a_different_ledger(self):
        self.stop()
        archive(self.session, {}, env_steps=3, env_limit=100)
        self.manager.budget = CallBudget(Path(self.temp.name) / 'original_manager.jsonl', 2)
        complete = self.manager.complete

        def charged(messages, tools):
            self.manager.budget.reserve('terminal', 'manager')
            return complete(messages, tools)

        self.manager.complete = charged
        self.manager.turns.append(('publish_materials', {'expected_version': 1, 'answer': 'Reviewed.'}))
        consolidate(self.session)
        other = CallBudget(Path(self.temp.name) / 'different_manager.jsonl', 2)
        other.reserve('terminal', 'manager')
        self.manager.budget = other
        with self.assertRaisesRegex(RuntimeError, 'database/ledger mismatch'):
            consolidate(self.session)


if __name__ == '__main__':
    unittest.main()
