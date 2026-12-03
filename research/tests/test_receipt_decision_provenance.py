"""Recorded cached-plan approval and proposal stay distinct from fresh frames."""

import copy
import unittest
from unittest.mock import patch

from snowball import readout
import test_evidence_budget
import test_manager


class ReceiptDecisionProvenance(unittest.TestCase):
    setUp = test_manager.ManagerTests.setUp
    tearDown = test_manager.ManagerTests.tearDown
    observation = test_manager.ManagerTests.observation
    manager = test_evidence_budget.EvidenceBudgetTests.manager

    def record(self, *, duplicate_approval=False, mismatch_stage=False):
        stage = {'expect_note': 'Watch whether clearance improves at this checkpoint.',
                 'targets': {'left_x': .2}, 'observe_after': True}
        proposer = self.session.evidence('policy_decision', {
            'tool': 'plan_motion', 'observation_id': self.post['id'],
            'arguments': {'stages': [stage]},
        })
        plan_id = 'original_plan'
        handle = 'second_window'
        self.session.evidence('compiled_plan_preview', {
            'plan_id': plan_id, 'owner_run': self.session.episode,
        })
        approval_observation = self.observation()
        decision = {'tool': 'execute_plan', 'observation_id': approval_observation['id'],
                    'arguments': {'plan_id': handle}}
        approved = self.session.evidence('policy_decision', decision)
        if duplicate_approval:
            self.session.evidence('policy_decision', decision)
        fresh = self.observation()
        attempt = 'approved_native_call'
        receipt = self.session.evidence('receipt', {
            'call_id': attempt, 'before_observation': fresh['id'], 'execution': 'complete',
            'executed_actions': 4, 'planned_actions': 4,
            'plan': {'stage_plan': plan_id, 'stage_index': 0, 'execution_handle': handle,
                     'stage_arguments': {**stage, 'observe_after': False} if mismatch_stage else stage,
                     'proposal_source_observation_id': self.post['id'],
                     'approval_source_observation_id': approval_observation['id'],
                     'approval_delivery': {'approval_native_attempt_id': attempt,
                                           'observation_id': approval_observation['id']}},
        })
        post = self.observation(after_receipt=receipt['id'])
        return proposer, approved, fresh, receipt, post, stage['expect_note']

    def test_evidence_and_trajectory_restore_the_authors_across_a_fresh_admission_frame(self):
        proposal, approval, fresh, receipt, post, note = self.record()
        manager = self.manager()
        result, parts = manager._evidence({'receipts': [receipt['id']]})
        self.assertEqual(parts, [])
        record = result['records'][1]
        digest = record['data']['action_digest']
        self.assertEqual(digest['source_refs'], {'before': fresh['id'], 'receipt': receipt['id'],
                         'post': post['id'], 'request': approval['id'], 'proposal': proposal['id']})
        manager._admit(result)
        self.assertEqual(manager.allowed, {fresh['id'], receipt['id'], post['id']})
        interval, = manager._intervals(self.session.episode, after=fresh['sequence'])['intervals']
        self.assertEqual(interval['intent'], note)
        self.assertNotIn(proposal['id'], manager.allowed)

    def test_ambiguous_approval_or_altered_stage_does_not_claim_proposal(self):
        *_, ambiguous, _, _ = self.record(duplicate_approval=True)
        _, approval, _, mismatch, _, _ = self.record(mismatch_stage=True)
        manager = self.manager()
        result, _ = manager._evidence({'ids': [ambiguous['id'], mismatch['id']]})
        sources = [r['data']['action_digest']['source_refs'] for r in result['records']]
        self.assertIsNone(sources[0]['request'])
        self.assertEqual(sources[1]['request'], approval['id'])
        self.assertTrue(all('proposal' not in pair for pair in sources))

    def test_optional_provenance_never_displaces_a_selected_record(self):
        *_, receipt, _, _ = self.record()
        manager = self.manager()
        source = receipt['id']
        ordinary = manager._record(source)
        answer = {'records': [ordinary]}
        ordinary['padding'] = ''
        ordinary['padding'] = 'x' * (24576 - readout.size(answer))
        with patch.object(manager, '_record', side_effect=lambda *_args, **_kwargs: copy.deepcopy(ordinary)):
            result, _ = manager._evidence({'ids': [source]})
        self.assertEqual(result, answer)

    def test_verified_sources_are_kept_before_a_command_schedule_under_the_read_budget(self):
        proposal, approval, _, receipt, _, _ = self.record()
        manager = self.manager()
        source = receipt['id']
        ordinary = manager._record(source)
        ordinary['padding'] = ''
        schedule = {'confirmed_controls': 4, 'details': 'x' * 500}
        sized = copy.deepcopy(ordinary)
        sized['data']['action_digest']['confirmed_command_schedule'] = schedule
        ordinary['padding'] = 'x' * (24576 - readout.size({'records': [sized]}))

        with (patch.object(manager, '_record', side_effect=lambda *_args, **_kwargs: copy.deepcopy(ordinary)),
              patch('snowball.management.evidence.summarize_commands', return_value=schedule)):
            result, _ = manager._evidence({'ids': [source]})

        record, = result['records']
        digest = record['data']['action_digest']
        self.assertEqual(record['id'], source)
        self.assertEqual(digest['source_refs']['request'], approval['id'])
        self.assertEqual(digest['source_refs']['proposal'], proposal['id'])
        self.assertNotIn('confirmed_command_schedule', digest)
        self.assertLessEqual(readout.size(result), 24576)
        manager._admit(result)
        self.assertEqual(manager.allowed, {source})
