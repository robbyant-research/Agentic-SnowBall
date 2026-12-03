"""Whole-process navigation finds middle windows without granting source authority."""
import copy
import json
from pathlib import Path
import unittest

import test_terminal as fixtures
from manager_fixtures import response
from snowball import episode_index
from snowball.terminal import archive, consolidate
from snowball.trace import RunTrace, append


class ProcessTimelineTests(unittest.TestCase):
    setUp = fixtures.TerminalTests.setUp
    tearDown = fixtures.TerminalTests.tearDown
    receipt = fixtures.TerminalTests.receipt

    def process(self):
        receipts = []
        for i in range(24):
            before = self.session.current_observation
            self.session.evidence('policy_decision', {'call_id': f'nav{i}', 'tool': 'move_eef',
                'observation_id': before['id'], 'arguments': {'note': f'public operation {i}'}})
            receipt = self.session.evidence('receipt', {'call_id': f'nav{i}',
                'before_observation': before['id'], 'execution': 'complete', 'executed_actions': 1,
                'env_start': i + 3, 'env_end': i + 4, 'policy_stop': False,
                'plan': {'trace': {'tool': 'move_eef'}, 'selected_actions': 1}})
            self.session.evidence('observation', {**before['data'], 'after_receipt': receipt['id'], 'env_step': i + 4})
            receipts.append(receipt['id'])
        return receipts

    def test_chronological_directory_keeps_first_middle_and_last(self):
        self.process()
        index = episode_index.build(self.trace.root)
        saved = copy.deepcopy(index)
        page = episode_index.process_directory(index)
        self.assertEqual([w['id'] for w in page['windows']], ['w01', 'w02', 'w03'])
        self.assertEqual([w['receipt_count'] for w in page['windows']], [8, 8, 8])
        self.assertIsNone(page['next_after'])
        self.assertLessEqual(episode_index._size(page), 4096)
        self.assertEqual(index, saved)
        self.assertNotIn('requested_world_translation_m', json.dumps(page))
        self.assertIn('not task phases', page['qualification'])

    def test_responses_ledger_links_historical_receipt_to_its_window(self):
        trace = RunTrace(Path(self.temp.name) / 'api-episode', {'transport': 'openai_responses'})
        decision = trace.event('policy_decision', {'tool': 'move_eef', 'arguments': {}})
        decision_time = json.loads(Path(decision['path']).read_text())['wall_time']
        attempt = {'attempt_id': 'native-move', 'role': 'policy',
                   'state': 'turn_complete', 'time': decision_time - 1}
        append(trace.root / 'api_calls.jsonl', attempt)
        receipt = trace.event('receipt', {'call_id': 'native-move', 'execution': 'complete',
                                          'executed_actions': 4})

        index = episode_index.build(trace.root)
        window, = episode_index.process_directory(index)['windows']
        self.assertEqual(window['receipt_count'], 1)
        self.assertEqual(window['receipt_sequences'], [receipt['sequence']] * 2)
        self.assertEqual(index['accounting']['environment_steps_by_tool'], {'move_eef': 4})

    def test_bounded_pages_recover_every_window_without_duplicates(self):
        self.process()
        index = episode_index.build(self.trace.root)
        after, found = 0, []
        for _ in range(10):
            page = episode_index.process_directory(index, after, budget_bytes=750)
            self.assertLessEqual(episode_index._size(page), 750)
            found.extend(w['id'] for w in page['windows'])
            if page['next_after'] is None:
                break
            self.assertGreater(page['next_after'], after)
            after = page['next_after']
        else:
            self.fail('Process cursor did not finish')
        self.assertEqual(found, ['w01', 'w02', 'w03'])

    def test_terminal_context_and_directory_tool_do_not_grant_raw_read_permission(self):
        receipts = self.process()
        self.receipt('finish_task', {'conclusion': 'public end', 'uncertainty': 'unknown'}, True)
        archive(self.session, {}, env_steps=27, env_limit=100)

        def read_directory(messages):
            initial = json.loads(messages[1]['content'])
            timeline = initial['process_timeline']
            self.assertEqual([w['id'] for w in timeline['windows']], ['w01', 'w02', 'w03'])
            return response('read_trajectory', {'run': self.session.episode, 'after': 0,
                'through': timeline['through'], 'directory': 'process'})

        self.manager.turns = [read_directory, ('publish_materials', {
            'expected_version': 1, 'answer': 'Only navigation inspected; no physical claim made.'})]
        result = consolidate(self.session)
        self.assertEqual(result['status'], 'PASS')
        self.assertTrue(set(receipts).isdisjoint(self.session.manager.allowed))
        self.assertEqual(self.store.revision, 0)
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM processed_intervals').fetchone()[0], 0)

    def test_cursor_cannot_cross_the_source_frontier(self):
        self.process()
        index = episode_index.build(self.trace.root)
        for after in (-1, True, index['through_sequence'] + 1):
            with self.assertRaises(ValueError):
                episode_index.process_directory(index, after)


if __name__ == '__main__':
    unittest.main()
