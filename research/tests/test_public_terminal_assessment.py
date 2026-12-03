"""The archived model judgment requires both an accepted reply and a public stop."""

import base64
from contextlib import closing
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx

from manager_fixtures import ScriptedManager
from snowball import episodes
from snowball.budget import CallBudget
from snowball.contracts import task_contract_id
from snowball.experience.body_return import read_at_completion
from snowball.experience.observation_recovery import recover_snapshot
from snowball.knowledge import function
from snowball.memory import MemoryStore
from snowball.session import MemorySession
from snowball.trace import RunTrace
from snowball.transport.openai_responses import OpenAIResponsesClient
from snowball.transport.providers import model_settings


class PublicTerminalAssessmentTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.store = MemoryStore(self.root / 'memory.sqlite')
        self.addCleanup(self.store.close)
        self.instruction = 'Fit the visible lid.'
        self.source = self.session('source', self.instruction)
        self.observation = self.source.evidence('observation', {'env_step': 3})
        self.arguments = {
            'observation_id': self.observation['id'],
            'conclusion': 'The visible lid sits flush.',
            'uncertainty': 'The underside remains occluded.',
            'all_required_conditions_supported': True,
        }

    def session(self, run, instruction):
        task = 'fit_lid'
        trace = RunTrace(self.root / run, {'transport': 'openai_responses'})
        session = MemorySession(trace, self.store, task=task, dependencies={})
        session.task_specification = session.evidence('task_specification', {
            'instruction': instruction,
            'contract_id': task_contract_id(task, instruction, None),
        })
        return session

    def record_stop(self, *, controls=0, body=None):
        def reply(request):
            body = json.loads(request.content)
            return httpx.Response(200, json={
                'id': 'resp_finish_example', 'status': 'completed',
                'model': body['model'], 'service_tier': body['service_tier'],
                'usage': {'input_tokens': 28, 'output_tokens': 9, 'total_tokens': 37},
                'output': [{'type': 'message', 'role': 'assistant', 'status': 'completed', 'content': [
                    {'type': 'output_text', 'text': json.dumps({
                        'tool': 'finish_task', 'arguments_json': json.dumps(self.arguments),
                    })},
                ]}],
            })

        image = b'\xff\xd8\xff\xd9'
        url = 'data:image/jpeg;base64,' + base64.b64encode(image).decode()
        reference = {'observation_id': self.observation['id'], 'camera': 'cam_head',
                     'temporal_role': 'new_observation', 'sha256': hashlib.sha256(image).hexdigest()}
        context = {'current_observation_id': reference['observation_id']}
        messages = [{'role': 'user', 'content': [
            {'type': 'text', 'text': '\n<SNOWBALL_CONTEXT>\n' + json.dumps(context) + '\n</SNOWBALL_CONTEXT>'},
            {'type': 'text', 'text': 'RGB_REFERENCE ' + json.dumps(reference)},
            {'type': 'image_url', 'image_url': {'url': url}},
        ]}]
        source_root = self.source.trace.root
        allowance = CallBudget(source_root / 'policy_budget.jsonl', 150)
        settings = model_settings({'model_transport': 'openai_responses', 'primary': {}, 'manager': {}})
        with httpx.Client(transport=httpx.MockTransport(reply)) as http:
            actor = OpenAIResponsesClient(source_root, role='policy', settings=settings['primary'],
                                          budget=allowance, http=http)
            actor.complete(messages, [function('finish_task', 'Record a public conclusion', {}, [])])
        self.assertEqual(allowance.view()['used'], 1)
        self.attempt = actor.last_attempt_id
        self.receipt = self.source.evidence('receipt', {
            'call_id': self.attempt,
            'before_observation': self.observation['id'],
            'execution': 'complete', 'policy_stop': True,
            'executed_actions': controls, 'env_start': 3, 'env_end': 3 + controls,
            'plan': {'trace': {'tool': 'finish_task', 'arguments': {
                **self.arguments, 'reason': self.arguments['conclusion'],
            }}},
        })
        self.confirmation = self.source.evidence('observation', {
            'env_step': 3 + controls, 'after_receipt': self.receipt['id'],
            **(body or {}),
        })

    def test_public_claim_survives_exact_detail_lookup_only(self):
        self.record_stop()
        episodes.begin(self.source, {})
        reader = self.session('reader', self.instruction)
        selector = {'level': 'episode', 'ids': [self.source.episode]}
        detail = json.loads(reader.query_experience({**selector, 'view': 'detail'}))['records'][0]
        assessment = detail['public_model_assessment']
        self.assertEqual(assessment['verdict'], 'model_declared_complete')
        self.assertEqual(assessment['native_attempt'], self.attempt)
        self.assertEqual(assessment['source_observation'], self.observation['id'])
        self.assertEqual(assessment['stop_receipt'], self.receipt['id'])
        self.assertEqual(assessment['confirmation_observation'], self.confirmation['id'])
        self.assertEqual(assessment['conclusion'], self.arguments['conclusion'])
        self.assertEqual(assessment['uncertainty'], self.arguments['uncertainty'])
        self.assertNotIn('official_success', detail)
        statement = json.loads(reader.query_experience(selector))['records'][0]
        self.assertNotIn('public_model_assessment', statement)
        changed = self.session('other_contract', 'Leave the visible lid open.')
        different = json.loads(changed.query_experience({**selector, 'view': 'detail'}))['records'][0]
        self.assertNotIn('public_model_assessment', different)
        changed.attach_manager(None)
        changed.manager.purpose = 'learn'
        changed.manager.frontier = changed.source_frontier()
        chain = changed.manager._record(detail['trace_entry']['chain'])
        self.assertNotIn('public_model_assessment', chain['data']['summary'])

    def test_missing_host_commit_keeps_only_the_mechanical_record(self):
        self.record_stop()
        (self.source.trace.root / 'api' / self.attempt / 'host_reply_committed.json').unlink()
        self.assert_assessment_absent()

    def test_moving_receipt_cannot_substitute_for_the_confirmed_stop(self):
        self.record_stop(controls=1)
        self.assert_assessment_absent()

    def record_measured_stop(self, *, change_confirmation=None):
        contract = {'id': 'test-contract', 'flange_to_action_translation_m': [0, 0, 0]}

        def body(x, q):
            return {
                'body_measurement_status': 'host_measured',
                'canonical_state': {
                    'coordinate_contract': contract,
                    'arms': {'left': {
                        'part_id': 'arm:left', 'part_version': 'left-test-version',
                        'action_pose_world_m_wxyz': [x, 0, 0, *q],
                        'action_dimensions': {'left_x': x},
                    }},
                },
            }

        start = self.source.evidence('observation', {'env_step': 0, **body(0, [1, 0, 0, 0])})
        config = self.source.evidence('known_config', {
            'coordinate_contract': contract,
            'episode_start_reference': {
                'source_observation': start['id'],
                'grasp_point_dimensions': {'left_x': 0},
            },
        })
        # A negated unit quaternion represents the same shortest 90 degree rotation.
        final = body(0.003, [-math.sqrt(0.5), 0, 0, -math.sqrt(0.5)])
        self.observation = self.source.evidence('observation', {'env_step': 3, **final})
        self.arguments['observation_id'] = self.observation['id']
        confirmed = deepcopy(final)
        if change_confirmation is not None:
            change_confirmation(confirmed)
        self.record_stop(body=confirmed)
        episodes.begin(self.source, {}, termination='primary_completion_claim')
        return start, config

    def test_terminal_readout_is_opt_in_and_grants_no_publication_permissions(self):
        start, config = self.record_measured_stop()
        client = ScriptedManager([
            ('publish_materials', {'expected_version': version, 'answer': 'Done', 'groups': []})
            for version in range(3)
        ])
        self.source.attach_manager(client)
        self.source.manager.run('Consolidate', 'learn')
        self.source.terminal_body_return = True
        self.source.manager.run('Consolidate', 'learn')
        self.assertFalse(self.source.manager.allowed)
        self.assertFalse(self.source.manager.seen_telemetry)
        self.assertFalse(self.source.manager.seen_images)
        self.source.manager.run('Review', 'review')
        baseline, candidate, review = [json.loads(messages[1]['content']) for messages in client.inputs]
        field = 'end_effector_displacement_from_start'
        self.assertNotIn(field, baseline['terminal_episode'][0])
        self.assertNotIn(field, review['terminal_episode'][0])
        measured = candidate['terminal_episode'][0].pop(field)
        self.assertEqual(baseline['terminal_episode'], candidate['terminal_episode'])
        self.assertEqual(measured['source_refs'], {
            'start_observation': start['id'],
            'start_configuration': config['id'],
            'source_observation': self.observation['id'],
            'stop_receipt': self.receipt['id'],
            'confirmation_observation': self.confirmation['id'],
        })
        self.assertEqual(measured['arms']['left']['translation_mm'], 3)
        self.assertAlmostEqual(measured['arms']['left']['rotation_deg'], 90)

    def test_changed_stopped_pose_and_unavailable_frontier_never_emit_a_readout(self):
        def drift(confirmed):
            confirmed['canonical_state']['arms']['left']['action_pose_world_m_wxyz'][0] += 0.001

        _, config = self.record_measured_stop(change_confirmation=drift)
        chain, = self.store.db.execute('SELECT chain_ref FROM episode_records').fetchone()
        for through in (self.confirmation['sequence'] - 1, self.source.source_frontier()[self.source.episode]):
            with self.subTest(through=through):
                self.assertIsNone(read_at_completion(
                    self.store, run=self.source.episode, chain=chain, configuration=config['id'],
                    through=through,
                ))

    def test_recovery_preserves_the_original_chain_and_exact_read_scope(self):
        self.record_stop()
        # This previously sealed version did not put the author's statement in the chain.
        with patch.object(episodes, 'from_completed_receipt', return_value=None):
            episodes.begin(self.source, {}, termination='primary_completion_claim')
        chain, = self.store.db.execute('SELECT chain_ref FROM episode_records').fetchone()
        source = self.source.trace.root / 'final_memory.sqlite'
        original = self.store.freeze(source)
        (source.parent / 'report.json').write_text(json.dumps({
            'status': 'PASS', 'sources_unchanged': True, 'task_outcome': 'NEEDS_WORK',
        }))
        output = self.root / 'recovered.sqlite'
        options = {'runs_dir': self.root, 'source_runs': [source.parent.name], 'include_assessments': True}
        result = recover_snapshot(source, output, **options)
        self.assertEqual(result['sources'][0]['assessment_status'], 'recovered')
        self.assertEqual(result['new_model_calls'], 0)
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), original['sha256'])

        restored, _ = MemoryStore.fork_snapshot(output, self.root / 'handoff.sqlite')
        with closing(restored):
            contract = task_contract_id('fit_lid', self.instruction, None)
            selector = {'ids': [self.source.episode]}
            detail, = episodes.read(restored, **selector, contract_id=contract, include_model_assessment=True)
            assessment = detail['public_model_assessment']
            self.assertEqual(detail['trace_entry']['chain'], chain)
            self.assertEqual(assessment['native_attempt'], self.attempt)
            self.assertEqual(assessment['conclusion'], self.arguments['conclusion'])
            self.assertEqual(assessment['uncertainty'], self.arguments['uncertainty'])
            self.assertEqual(assessment['stop_receipt'], self.receipt['id'])
            self.assertNotIn('task_outcome', detail)
            ordinary, = episodes.read(restored, **selector, contract_id=contract)
            foreign, = episodes.read(restored, **selector, contract_id='unrelated', include_model_assessment=True)
            self.assertNotIn('public_model_assessment', ordinary)
            self.assertNotIn('public_model_assessment', foreign)
            sequence = detail['revision']
            invisible = episodes.read(restored, **selector, contract_id=contract, include_model_assessment=True,
                                      frontier={self.source.episode: sequence - 1})
            self.assertEqual(invisible, [])

        replay = recover_snapshot(output, self.root / 'repeated.sqlite', **options)
        self.assertEqual(replay['sources'][0]['assessment_status'], 'already_recovered')

    def assert_assessment_absent(self):
        episodes.begin(self.source, {})
        records = episodes.read(self.store, ids=[self.source.episode],
                                contract_id=task_contract_id('fit_lid', self.instruction, None),
                                include_model_assessment=True)
        self.assertEqual(len(records), 1)
        self.assertNotIn('public_model_assessment', records[0])
