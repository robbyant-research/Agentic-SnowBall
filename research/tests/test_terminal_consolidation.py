"""Terminal learning uses public witnesses, one transaction and the existing ledger."""
import json
from pathlib import Path
import unittest

import test_terminal as fixtures
from snowball.budget import CallBudget
from snowball.terminal import archive, consolidate, finalize
from snowball.trace import write_once


class TerminalConsolidationTests(unittest.TestCase):
    setUp = fixtures.TerminalTests.setUp
    tearDown = fixtures.TerminalTests.tearDown
    receipt = fixtures.TerminalTests.receipt

    def end(self, tool='finish_task'):
        self.receipt(tool, {'conclusion': 'Public visible goals appear supported',
                            'uncertainty': 'Internal task state unobserved'}, True)
        archive(self.session, {}, env_steps=3, env_limit=100)
        self.manager.turns.append(('publish_materials', {
            'expected_version': 1, 'answer': 'Reviewed public process; no unsupported rule added.'}))

    def test_primary_completion_triggers_learning_without_certifying_success(self):
        self.end()
        result = consolidate(self.session)
        initial = json.loads(self.manager.inputs[-1][1]['content'])
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(result['trigger'], 'primary_completion_claim')
        self.assertEqual(initial['purpose'], 'learn')
        self.assertTrue(initial['terminal_episode'])
        self.assertEqual(result['policy_cli_invocations'], 0)
        self.assertEqual(result['robot_actions'], 0)
        self.assertEqual(self.store.revision, 0)  # A valid review need not invent knowledge.

    def test_private_evaluation_is_not_admitted_to_learning_messages(self):
        self.trace.event('evaluation', {'official_success': False, 'hidden': 'PRIVATE_SENTINEL_173'},
                         visibility='private')
        self.end()
        consolidate(self.session)
        delivered = json.dumps(self.manager.inputs[-1], ensure_ascii=False)
        self.assertNotIn('PRIVATE_SENTINEL_173', delivered)
        self.assertNotIn('official_success', delivered)

    def test_actor_give_up_still_organizes_failure_process(self):
        self.end('give_up')
        self.assertEqual(consolidate(self.session)['trigger'], 'primary_give_up')
        self.assertEqual(json.loads(self.manager.inputs[-1][1]['content'])['purpose'], 'learn')

    def test_pure_execution_boundary_without_actor_end_does_not_trigger(self):
        archive(self.session, {}, env_steps=3, env_limit=100)
        self.assertEqual(consolidate(self.session)['reason'], 'no_accepted_actor_end_claim')
        self.assertEqual(len(self.manager.inputs), 1)

    def test_native_step_cap_consolidates_publicly_before_evaluation(self):
        self.receipt()
        self.manager.turns.append(('publish_materials', {'expected_version':1, 'answer':'Reviewed public process'}))

        def evaluate():
            self.assertTrue((self.trace.root/'terminal_consolidation.json').is_file())
            return 'private-result'

        report, outcome = finalize(self.session, {}, env_steps=4, env_limit=4, evaluate=evaluate)
        self.assertEqual(report['status'], 'PASS')
        terminal = report['terminal_consolidation']
        self.assertEqual(terminal['trigger'], 'external_execution_limit')
        self.assertNotIn('accepted_stop_receipt', terminal['identity'])
        self.assertEqual(terminal['policy_cli_invocations'], 0)
        self.assertEqual(terminal['robot_actions'], 0)
        self.assertEqual(outcome, 'private-result')

    def test_host_allowance_requires_exhausted_ledger(self):
        self.receipt()
        self.session.budget = CallBudget(Path(self.temp.name)/'primary.jsonl', 1)
        report, _ = finalize(self.session, {}, env_steps=4, env_limit=100,
            allowance_stop=True, evaluate=lambda:None)
        self.assertEqual(report['status'], 'NEEDS_WORK')
        self.assertEqual(len(self.manager.inputs), 1)

    def test_exhausted_host_allowance_with_no_movement_needs_no_terminal_call(self):
        self.session.budget = CallBudget(Path(self.temp.name)/'primary.jsonl', 1)
        self.session.budget.reserve('last', 'policy')
        report, _ = finalize(self.session, {}, env_steps=0, env_limit=100,
            allowance_stop=True, evaluate=lambda:None)
        self.assertEqual(report['status'], 'PASS')
        self.assertEqual(report['terminal_consolidation']['reason'], 'no_executed_interval_at_host_boundary')
        self.assertEqual(len(self.manager.inputs), 1)

    def test_host_boundary_does_not_learn_from_unknown_execution(self):
        current = self.session.current_observation
        self.session.evidence('receipt', {'before_observation':current['id'], 'execution':'outcome_unknown',
            'executed_actions':1,'env_start':3,'env_end':4})
        report, _ = finalize(self.session, {}, env_steps=4, env_limit=4, evaluate=lambda:None)
        self.assertEqual(report['status'], 'NEEDS_WORK')
        self.assertEqual(len(self.manager.inputs), 1)

    def test_operator_stop_overrides_concurrent_budget_boundary(self):
        self.receipt()
        report, _ = finalize(self.session, {}, env_steps=4, env_limit=4,
            operator_stop=True, evaluate=lambda:None)
        self.assertEqual(report['execution_termination'], 'operator_stop')
        self.assertEqual(report['terminal_consolidation']['reason'], 'operator_stop')
        self.assertEqual(len(self.manager.inputs), 1)

    def test_completed_transaction_is_not_replayed(self):
        self.end()
        first = consolidate(self.session)
        count = len(self.manager.inputs)
        self.assertEqual(consolidate(self.session), first)
        self.assertEqual(len(self.manager.inputs), count)

    def test_completed_predecessor_is_not_automatically_consolidated_twice(self):
        from snowball.episodes import previous_for_consolidation
        self.end()
        self.assertIsNotNone(previous_for_consolidation(self.store, 'next_episode'))
        consolidate(self.session)
        self.assertIsNone(previous_for_consolidation(self.store, 'next_episode'))
        row = self.store.db.execute('SELECT summary FROM episode_records WHERE run=?',
                                   (self.session.episode,)).fetchone()
        self.assertEqual(json.loads(row['summary'])['terminal_consolidation']['status'], 'PASS')

    def test_unresolved_started_transaction_is_never_automatically_reissued(self):
        self.end()
        write_once(self.trace.root / 'terminal_consolidation_started.json', {'episode': self.session.episode})
        with self.assertRaisesRegex(RuntimeError, 'no automatic retry'):
            consolidate(self.session)
        self.assertEqual(len(self.manager.inputs), 1)

    def test_existing_manager_ledger_and_remaining_allowance_are_preserved(self):
        self.end()
        self.manager.budget = CallBudget(Path(self.temp.name) / 'manager.jsonl', 2)
        self.manager.budget.reserve('already_used', 'manager')
        complete = self.manager.complete

        def charged(messages, tools):
            self.manager.budget.reserve('terminal', 'manager')
            return complete(messages, tools)

        self.manager.complete = charged
        result = consolidate(self.session)
        self.assertEqual(result['manager_allowance_before']['used'], 1)
        self.assertEqual(result['manager_allowance_after']['used'], 2)
        self.assertEqual(result['manager_allowance_after']['limit'], 2)
        self.assertEqual(result['manager_cli_invocations'], 1)

    def test_exhausted_allowance_records_incomplete_without_a_model_call(self):
        self.end()
        self.manager.budget = CallBudget(Path(self.temp.name) / 'manager.jsonl', 1)
        self.manager.budget.reserve('last_existing_call', 'manager')
        result = consolidate(self.session)
        self.assertEqual(consolidate(self.session), result)
        self.assertEqual(len(self.manager.inputs), 1)
        checkpoint = json.loads((self.trace.root / 'terminal_consolidation.json').read_text())
        self.assertEqual(checkpoint['status'], 'DEFERRED_ALLOWANCE')
        self.assertEqual(self.manager.budget.view()['used'], 1)
        from snowball.episodes import previous_for_consolidation
        pending = previous_for_consolidation(self.store, 'next_episode')
        self.assertEqual(pending['terminal_consolidation_status'], 'DEFERRED_ALLOWANCE')

    def test_operator_stop_prevents_additional_inference(self):
        self.end()
        (self.trace.root / 'STOP').write_text('operator stop\n')
        self.assertEqual(consolidate(self.session)['reason'], 'operator_stop')
        self.assertEqual(len(self.manager.inputs), 1)

    def test_running_physics_is_not_a_terminal_learning_source(self):
        with self.assertRaisesRegex(ValueError, 'ended physical execution'):
            consolidate(self.session)
        self.assertEqual(len(self.manager.inputs), 1)

    def test_rejected_finish_intent_does_not_qualify(self):
        self.session.evidence('policy_decision', {'tool': 'finish_task', 'arguments': {'conclusion': 'unaccepted'}})
        archive(self.session, {}, env_steps=3, env_limit=100)
        self.assertEqual(consolidate(self.session)['reason'], 'no_accepted_actor_end_claim')
        self.assertEqual(len(self.manager.inputs), 1)

    def test_accepted_end_at_resource_boundary_still_qualifies(self):
        self.receipt('finish_task', {'conclusion': 'public claim', 'uncertainty': 'unknown'}, True)
        archive(self.session, {}, env_steps=100, env_limit=100)
        self.manager.turns.append(('publish_materials', {'expected_version': 1, 'answer': 'Public record reviewed.'}))
        self.assertEqual(consolidate(self.session)['trigger'], 'primary_completion_claim')

    def test_unknown_execution_or_mismatched_final_observation_does_not_qualify(self):
        self.end()
        self.session.last_receipt['data']['execution'] = 'outcome_unknown'
        self.assertEqual(consolidate(self.session)['reason'], 'no_accepted_actor_end_claim')
        self.session.last_receipt['data']['execution'] = 'complete'
        self.session.current_observation['data']['after_receipt'] = 'different_receipt'
        self.assertEqual(consolidate(self.session)['reason'], 'no_accepted_actor_end_claim')
        self.assertEqual(len(self.manager.inputs), 1)


if __name__ == '__main__':
    unittest.main()
