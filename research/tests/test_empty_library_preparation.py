"""Check cold preparation through the ordinary actor and recovery entry points."""

from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from manager_fixtures import OfflineIndex, PreparationClient
from snowball.budget import CallBudget
from snowball.management.startup import EMPTY_PREPARATION
from snowball.memory import MemoryStore
from snowball.session import MemorySession
from snowball.terminal import restore_session
from snowball.trace import RunTrace, write_once


class EmptyLibraryPreparationTests(unittest.TestCase):
    def setUp(self):
        self.resources = self.enterContext(ExitStack())
        self.directory = Path(self.enterContext(TemporaryDirectory()))

    def session(self, label, *, enabled=True):
        root = self.directory / label
        trace = RunTrace(root / 'episode', {
            'task': 'task',
            'perception_profile': 'rgbd_calibrated',
            EMPTY_PREPARATION: enabled,
        })
        store = MemoryStore(root / 'memory.sqlite')
        self.resources.callback(store.close)
        session = MemorySession(
            trace, store, task='task', dependencies={'body': 'b'}, decision_learning=True,
            retrieval_index=OfflineIndex(), empty_library_preparation=enabled,
        )
        client = PreparationClient()
        client.budget = CallBudget(root / 'manager.jsonl', 100)
        session.budget = CallBudget(root / 'primary.jsonl', 150)
        session.attach_manager(client)
        observation = session.evidence('observation', {
            'state': {}, 'control_elapsed_s': 0, 'instruction': 'Complete the task.',
            'dependencies': {'body': 'b'},
        })
        session.evidence('known_config', {
            'episode_start_reference': {'source_observation': observation['id']},
        })
        return session

    def refresh(self, session):
        rgb_reference = json.dumps({
            'observation_id': session.current_observation['id'],
            'temporal_role': 'new_observation',
        })
        messages = [{'role': 'user', 'content': [
            {'type': 'text', 'text': 'RGB_REFERENCE ' + rgb_reference},
            {'type': 'image_url', 'image_url': {'url': 'fixture-only'}},
        ]}]
        session.refresh_context(messages, None)
        return session.manager.prefix_view()

    def events(self, session, kind):
        rows = map(json.loads, (session.trace.root / 'events.jsonl').read_text().splitlines())
        return [json.loads(Path(row['path']).read_text()) for row in rows if row['kind'] == kind]

    def test_exact_empty_prefix_without_managed_publication_and_with_later_manager(self):
        normal = self.session('normal', enabled=False)
        baseline = self.refresh(normal)
        self.assertEqual(len(normal.manager.client.inputs), 1)
        session = self.session('empty')
        prepared = self.refresh(session)
        self.assertEqual({**prepared, 'version': baseline['version']}, baseline)
        self.assertEqual(prepared['version'], 0)
        self.assertEqual(session.manager.client.inputs, [])
        self.assertEqual(session.manager.client.budget.view()['remaining'], 100)
        self.assertEqual(self.events(session, 'manager_group_publication'), [])
        self.refresh(session)
        checkpoint, = self.events(session, EMPTY_PREPARATION)
        self.assertEqual(checkpoint['payload']['preparation_sha256'], sha256(
            json.dumps(prepared, ensure_ascii=False).encode()
        ).hexdigest())
        self.assertEqual(checkpoint['payload']['material_scope'], session.manager.material_scope())
        result = session.manager.run('Inspect this new public evidence', 'review')
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(session.manager.version, 1)
        self.assertEqual(len(session.manager.client.inputs), 1)

    def test_retains_normal_preparation_with_earlier_evidence_or_charged_allowance(self):
        inherited = self.session('inherited')
        prior = RunTrace(self.directory / 'prior', {})
        source = prior.event('receipt', {'executed_actions': 3})
        inherited.store.register(source, {'executed_actions': 3})
        self.assertEqual(inherited.store.revision, 0)
        charged = self.session('charged')
        charged.manager.client.budget.reserve('uncertain-attempt', 'manager')
        amended = self.session('amended')
        amended.evidence('task_clarification_request', {'question': 'Which scope?'})
        advanced = self.session('advanced')
        advanced.evidence('observation', {
            'state': {}, 'control_elapsed_s': 0, 'dependencies': {'body': 'b'},
        })
        for session in (inherited, charged, amended, advanced):
            with self.subTest(session=session.trace.root.parent.name):
                self.refresh(session)
                self.assertEqual(len(session.manager.client.inputs), 1)
                self.assertEqual(self.events(session, EMPTY_PREPARATION), [])

    def test_terminal_restore_checks_original_checkpoint(self):
        session = self.session('recoverable')
        self.refresh(session)
        write_once(session.trace.root / 'report.json', {'status': 'PASS'})
        restored, _ = restore_session(
            RunTrace(self.directory / 'restored', {}), session.store, session.trace.root,
            PreparationClient(),
        )
        self.assertTrue(restored.manager.prepared)
        self.assertIsNone(restored.manager.publication)
        self.assertIsNone(restored.manager.previous_result)
        self.assertEqual(restored.manager.version, 0)

        checkpoint, = self.events(session, EMPTY_PREPARATION)
        (session.trace.root / 'events' / f"e{checkpoint['sequence']:06d}.json").write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Terminal source evidence changed'):
            restore_session(
                RunTrace(self.directory / 'tampered', {}), session.store, session.trace.root,
                PreparationClient(),
            )


if __name__ == '__main__':
    unittest.main()
