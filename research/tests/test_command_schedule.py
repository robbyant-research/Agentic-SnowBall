"""Receipt reads summarize confirmed targets without gaining wider read authority."""
import copy
from pathlib import Path
import unittest
from unittest.mock import patch

from snowball import readout
import test_evidence_budget
import test_manager


class CommandScheduleTests(unittest.TestCase):
    setUp = test_manager.ManagerTests.setUp
    tearDown = test_manager.ManagerTests.tearDown
    observation = test_manager.ManagerTests.observation
    manager = test_evidence_budget.EvidenceBudgetTests.manager

    def record(self, actions, *, unknown=False, skipped_ack=None):
        intent = self.trace.event('action_intent', {})
        commands, acknowledgments = [], []
        count = len(actions) - unknown
        for index, action in enumerate(actions):
            command = self.trace.event(
                'command', {'intent': intent['id'], 'index': index, 'action': action},
            )
            commands.append(command['id'])
            if index < count and index != skipped_ack:
                acknowledgments.append(self.trace.event(
                    'command_receipt', {'command': command['id'], 'env_step': 11 + index},
                ))
        receipt = self.session.evidence('receipt', {
            'intent': intent['id'], 'before_observation': self.post['id'],
            'execution': 'outcome_unknown' if unknown else 'partial',
            'executed_actions': count, 'planned_actions': len(actions) + 3,
            'command_refs': commands, 'unknown_command': commands[-1] if unknown else None,
            'env_start': 10, 'env_end': 10 + count,
        })
        post = self.observation(after_receipt=receipt['id'])
        return receipt, post, acknowledgments

    @staticmethod
    def digest(record):
        return record['data']['action_digest']

    def test_exact_schedule_in_selected_receipt_and_no_new_authority(self):
        actions = [{'grip': [int(i >= 3)], 'pose': [i, 0], 'motor': 0.5} for i in range(6)]
        receipt, post, acknowledgments = self.record(actions)
        manager = self.manager()
        answer, parts = manager._evidence({'receipts': [receipt['id']]})
        self.assertEqual(parts, [])
        self.assertEqual(answer['delivered_sources'], [self.post['id'], receipt['id'], post['id']])
        digest = self.digest(answer['records'][1])
        actual = digest['confirmed_command_schedule']
        self.assertEqual(actual['confirmed_controls'], 6)
        self.assertFalse(actual['ends_before_unknown_command'])
        self.assertEqual(actual['channels'], {
            'grip': {'target_runs': 2, 'spans': [[1, 3, [0]], [4, 6, [1]]]},
            'pose': {'target_runs': 6},
            'motor': {'target_runs': 1, 'spans': [[1, 6, 0.5]]},
        })
        self.assertEqual(len(actual['source_chain_sha256']), 64)
        self.assertIsNone(digest['measured'])
        self.assertFalse(manager.allowed)
        manager._admit(answer)
        self.assertEqual(manager.allowed, set(answer['delivered_sources']))
        with self.assertRaisesRegex(ValueError, 'unregistered'):
            manager._evidence({'ids': [acknowledgments[0]['id']]})

    def test_unknown_target_is_never_in_confirmed_schedule(self):
        receipt, _, _ = self.record([{'axis': [0]}, {'axis': [0]}, {'axis': [99]}], unknown=True)
        answer, _ = self.manager()._evidence({'ids': [receipt['id']]})
        actual = self.digest(answer['records'][0])['confirmed_command_schedule']
        self.assertTrue(actual['ends_before_unknown_command'])
        self.assertEqual(actual['confirmed_controls'], 2)
        self.assertEqual(actual['channels']['axis']['spans'], [[1, 2, [0]]])

    def test_missing_or_changed_command_receipt_keeps_the_ordinary_read(self):
        missing, _, _ = self.record([{'axis': [0]}, {'axis': [1]}], skipped_ack=1)
        changed, _, accepted = self.record([{'axis': [0]}])
        path = Path(accepted[0]['path'])
        path.write_bytes(path.read_bytes() + b' ')
        manager = self.manager()
        answer, _ = manager._evidence({'ids': [missing['id'], changed['id'], self.receipt['id']]})
        self.assertEqual(len(answer['records']), 3)
        self.assertTrue(all('confirmed_command_schedule' not in self.digest(record)
                            for record in answer['records']))

    def test_schedule_cannot_cause_a_complete_record_to_paginate(self):
        receipt, _, _ = self.record([{'axis': [0]}, {'axis': [1]}])
        manager = self.manager()
        source = receipt['id']
        ordinary = manager._record(source)
        answer = {'records': [ordinary]}
        ordinary['padding'] = ''
        ordinary['padding'] = 'x' * (24576 - readout.size(answer))
        with patch.object(manager, '_record', side_effect=lambda *_args, **_kwargs: copy.deepcopy(ordinary)):
            result, _ = manager._evidence({'ids': [source]})
        self.assertEqual(result, answer)
