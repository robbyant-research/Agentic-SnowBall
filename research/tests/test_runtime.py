import unittest
import tempfile,hashlib
from pathlib import Path
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from snowball.cli import main
from snowball.transport.configure import configure_models
from snowball.runtime import configuration,model_options,select
from snowball.memory import MemoryStore
from snowball.transport.providers import model_settings

class Runtime(unittest.TestCase):
    def test_model_options_accept_legacy_and_explicit_standard_protocols(self):
        old = {'primary': {'calls_per_episode': 150}, 'manager': {'calls_per_episode': 100}}
        self.assertEqual(model_options(old), (False, {'primary': None, 'manager': 'fast'}))
        self.assertEqual(model_options({**old, 'model_transport': 'codex_cli'}),
                         (False, {'primary': None, 'manager': 'fast'}))
        explicit = {role: {**settings, 'service_tier': 'default'} for role, settings in old.items()}
        self.assertEqual(model_options({**explicit, 'decision_learning': True}),
                         (True, {'primary': 'default', 'manager': 'default'}))
        for invalid in ({**old, 'decision_learning': 'false'},
                        {**old, 'manager': {'service_tier': None}},
                        {**old, 'primary': {'service_tier': 'unknown'}}):
            with self.assertRaises(ValueError):
                model_options(invalid)

    def test_same_task_selects_its_exact_layout_and_rejects_ambiguity(self):
        rows={'tasks':[{'order':1,'task':'same','layout':22},{'order':2,'task':'same','layout':3}]}
        self.assertEqual(select(rows,'same',3)['order'],2)
        with self.assertRaises(ValueError):select(rows,'same',9)
        with self.assertRaises(ValueError):select({'tasks':rows['tasks']*2},'same',3)

    def test_exact_response_modes_keep_roles_and_limits(self):
        primary = {'model': 'gpt-6-astra', 'effort': 'medium', 'service_tier': 'default'}
        manager = {'model': 'gpt-6.1-sol', 'effort': 'xhigh', 'service_tier': 'fast'}
        frozen = {'model_transport': 'openai_responses', 'primary': primary, 'manager': manager}
        roles = model_settings(frozen)
        self.assertEqual([(x.effort, x.tier, x.compact_threshold, x.background_timeout)
                          for x in roles.values()],
                         [('medium', 'default', 200000, None), ('xhigh', 'priority', 380000, None)])
        historical = {
            **frozen, 'responses_background_timeout_seconds': 1800,
            'primary': {**primary, 'compact_threshold': 258400, 'max_output_tokens': 32768},
            'manager': {**manager, 'service_tier': 'default', 'compact_threshold': 475000,
                        'max_output_tokens': 32768, 'queue_recovery_seconds': 600},
        }
        roles = model_settings(historical)
        self.assertEqual([(x.background_timeout, x.compact_threshold, x.tier) for x in roles.values()],
                         [(1800, 258400, 'default'), (1800, 475000, 'default')])
        self.assertEqual(roles['manager'].queue_recovery_seconds, 600)

    def test_new_protocol_pins_api_and_legacy_keeps_cli(self):
        draft = {'primary': {'calls_per_episode': 81}, 'manager': {'calls_per_episode': 64}}
        prepared = configure_models(draft)
        self.assertNotIn('model_transport', draft)
        self.assertEqual(prepared['model_transport'], 'openai_responses')
        self.assertEqual(prepared['primary']['calls_per_episode'], 81)
        self.assertEqual(prepared['manager']['api']['compact_threshold'], 380000)
        self.assertEqual([role.backend for role in model_settings(draft).values()], ['codex_cli', 'codex_cli'])
        self.assertEqual([role.backend for role in model_settings(prepared).values()],
                         ['openai_responses', 'openai_responses'])

    def test_configure_pins_decision_learning_for_new_protocols(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'draft.json'
            for name, draft, options, backend, enabled in (
                    ('api', {}, [], 'openai_responses', True),
                    ('cli', {}, ['--transport', 'codex_cli'], 'codex_cli', True),
                    ('control', {'decision_learning': False}, [], 'openai_responses', False)):
                with self.subTest(name=name), redirect_stdout(StringIO()):
                    original = json.dumps(draft)
                    source.write_text(original)
                    destination = root / f'{name}.json'
                    main(['configure', str(source), str(destination), *options])
                    frozen = json.loads(destination.read_text())
                    self.assertEqual(source.read_text(), original)
                    self.assertEqual(frozen['model_transport'], backend)
                    self.assertIs(frozen['decision_learning'], enabled)
                    self.assertIs(model_options(frozen)[0], enabled)

            source.write_text('{"decision_learning": "false"}')
            destination = root / 'invalid.json'
            with redirect_stderr(StringIO()) as diagnostic, self.assertRaises(SystemExit):
                main(['configure', str(source), str(destination)])
            self.assertIn('decision_learning must be a boolean', diagnostic.getvalue())
            self.assertFalse(destination.exists())

    def test_role_override_resolves_the_matching_preset(self):
        draft = {'primary': {'transport': 'codex_cli', 'calls_per_episode': 22}}

        prepared = configure_models(draft)
        primary, manager = model_settings(prepared).values()

        self.assertEqual((primary.backend, primary.tier), ('codex_cli', 'default'))
        self.assertEqual((manager.backend, manager.tier), ('openai_responses', 'priority'))
        self.assertEqual(prepared['primary']['calls_per_episode'], 22)
        self.assertNotIn('api', prepared['primary'])

    def test_resource_roots_ports_and_devices_are_explicit(self):
        a=configuration({'runtime':{'root':'/data/runtime/a','server_port':19099,'gpu':0}})
        b=configuration({'runtime':{'root':'/data/runtime/b','server_port':19101,'gpu':0}})
        self.assertNotEqual(a[0],b[0]);self.assertNotEqual(a[1],b[1])
        with self.assertRaises(KeyError):configuration({})
        with self.assertRaises(ValueError):configuration({'runtime':{'root':'relative','server_port':19101,'gpu':0}})
    def test_actual_fork_initializes_indexes_after_copy_and_preserves_sealed_source(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);source=MemoryStore(root/'source_work.sqlite')
            source.db.execute('DROP INDEX decisions_revision');source.db.commit()
            sealed=root/'sealed.sqlite';source.freeze(sealed);source.close()
            before=hashlib.sha256(sealed.read_bytes()).hexdigest()
            fork,_=MemoryStore.fork_snapshot(sealed,root/'branch.sqlite')
            plan=[tuple(r) for r in fork.db.execute('EXPLAIN QUERY PLAN SELECT patch FROM decisions WHERE revision=? AND accepted=1',(1,))]
            self.assertTrue(any('decisions_revision' in r[-1] for r in plan))
            self.assertEqual(fork.revision,0);fork.close()
            self.assertEqual(hashlib.sha256(sealed.read_bytes()).hexdigest(),before)
