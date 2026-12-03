"""Exercise source, time and retention gates using the real Responses host adapter."""

import base64
from contextlib import closing
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

import httpx

from manager_fixtures import OfflineIndex, ScriptedManager
from snowball.experience.actor_delivery import automatic_experience
from snowball.experience.actor_history import add_original_observation
from snowball.experience.actor_observations import collect, read, read_archived
from snowball.experience.observation_recovery import recover_snapshot
from snowball.experience.witness_attribution import ACTOR_OBSERVATION_VIEW, BASIS, record_attribution
from snowball.management.protocol import manager_tools
from snowball.knowledge import read_experience
from snowball.memory import MemoryStore
from snowball.readout import size
from snowball.session import MemorySession
from snowball.terminal import archive
from snowball.trace import RunTrace
from snowball.transport.actor_context import ActorTurn
import test_openai_responses as responses


class ActorArchiveTests(unittest.TestCase):
    client = responses.ResponsesTests.client

    def setUp(self):
        responses.ResponsesTests.setUp(self)
        self.trace = RunTrace(self.root / 'episode', {'transport': 'openai_responses'})
        self.root = self.trace.root
        self.store = MemoryStore(self.root / 'working.sqlite')
        self.addCleanup(self.store.close)
        self.session = MemorySession(self.trace, self.store, task='synthetic', dependencies={},
                                     retrieval_index=OfflineIndex(), archive_actor_observations=True)
        self.session.task_instruction = 'Observe the public task.'
        self.rgb = b'\xff\xd8\xff\xd9'
        self.digest = sha256(self.rgb).hexdigest()
        self.messages = []

    def observation(self, **payload):
        frame = self.session.evidence('observation', {
            'images': {'cam_head': {'sha256': self.digest}}, **payload,
        })
        ref = {'observation_id': frame['id'], 'camera': 'cam_head',
               'temporal_role': 'new_observation', 'sha256': self.digest,
               'source_RGB_sha256': self.digest, 'view_kind': 'full'}
        scope = json.dumps({'current_observation_id': frame['id']})
        self.messages.append({'role': 'user', 'content': [
            {'type': 'text', 'text': f'Observed frame\n<SNOWBALL_CONTEXT>\n{scope}\n</SNOWBALL_CONTEXT>'},
            {'type': 'text', 'text': 'RGB_REFERENCE ' + json.dumps(ref)},
            {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' +
                                                base64.b64encode(self.rgb).decode()}},
        ]})
        return frame

    def run_context(self, *, compact_at=None, fresh_execution_observation=False):
        annotations = (
            {'note': 'I will try to move.'},
            {'note': 'The object looks offset.', 'uncertainty': 'One edge is occluded.'},
            {'note': 'The same edge is still occluded.'},
        )

        def provider(request):
            result = responses.ResponsesTests.answer(self, request).json()
            ordinal = len(self.requests)
            result['output'][-1]['content'][0]['text'] = json.dumps({
                'tool': 'report', 'arguments_json': json.dumps(annotations[ordinal - 1]),
            })
            if ordinal == compact_at:
                result['output'].insert(0, {'type': 'compaction', 'encrypted_content': 'opaque'})
            return httpx.Response(200, json=result)

        actor = self.client(provider)
        before = self.observation()
        action = self.turn(actor)
        execution_before = self.session.evidence('observation', {}) if fresh_execution_observation else before
        receipt = self.session.evidence('receipt', {'call_id': action, 'before_observation': execution_before['id'],
            'execution': 'partial', 'executed_actions': 3, 'env_start': 5, 'env_end': 8})
        after = self.observation(after_receipt=receipt['id'])
        first_note = self.turn(actor)
        midway = self.session.evidence('public_boundary', {})
        self.turn(actor)
        end = self.session.evidence('public_boundary', {})
        return before, receipt, after, first_note, midway, end

    def turn(self, actor, tools=responses.TOOLS):
        reply = actor.complete(self.messages, tools)['choices'][0]['message']
        attempt = reply['tool_calls'][0]['id']
        self.messages.extend([reply, {'role': 'tool', 'tool_call_id': attempt, 'content': 'Host receipt'}])
        return attempt

    def legacy_recording(self, status):
        _, receipt, _, _, _, end = self.run_context()
        self.session.archive_actor_observations = False
        self.session.task_specification = self.session.evidence('task_specification', {
            'contract_id': 'original_contract', 'instruction': self.session.task_instruction,
        })
        archive(self.session, {}, env_steps=8, env_limit=50)
        source = self.root / 'final_memory.sqlite'
        self.store.freeze(source)
        (self.root / 'report.json').write_text(json.dumps({
            'status': status, 'sources_unchanged': True, 'task_outcome': 'FAIL',
        }))
        return source, receipt, end

    def test_recover_sealed_legacy_observations_and_keep_the_original_chain(self):
        source, receipt, end = self.legacy_recording('PASS')
        destination = self.root.parent / 'recovered.sqlite'
        source_manifest = source.with_suffix('.manifest.json').read_bytes()
        expected = read(collect(self.root, through=end['sequence'], continuations=True), receipt['id'])
        self.assertIsNotNone(expected)
        before = self.session.source_frontier()
        self.assertEqual(read_archived(self.store, before, receipt['id'])['status'], 'unavailable')
        options = {'runs_dir': self.root.parent, 'source_runs': [self.root.name]}
        result = recover_snapshot(source, destination, **options)
        self.assertEqual(result['sources'][0]['status'], 'recovered')
        self.assertEqual(result['sources'][0]['original_statements'], 2)
        self.assertEqual(source.with_suffix('.manifest.json').read_bytes(), source_manifest)
        restored, _ = MemoryStore.fork_snapshot(destination, self.root.parent / 'next_episode.sqlite')
        with closing(restored):
            self.assertEqual(read_archived(restored, before, receipt['id']), expected)
            self.assertEqual(read_archived(restored, {self.root.name: end['sequence']}, receipt['id'])['status'],
                             'unavailable')
            self.assertEqual(restored.db.execute('SELECT COUNT(*) FROM actor_observation_search').fetchone()[0], 2)
        repeated = recover_snapshot(destination, self.root.parent / 'repeated.sqlite', **options)
        self.assertEqual(repeated['sources'][0]['status'], 'already_recovered')
        self.assertEqual(repeated['sources'][0]['chain_sha256'], result['sources'][0]['chain_sha256'])

    def test_recovery_rejects_closed_database_from_failed_runtime(self):
        source, _, _ = self.legacy_recording('NEEDS_WORK')
        destination = self.root.parent / 'recovered.sqlite'
        with self.assertRaisesRegex(ValueError, 'has not closed normally'):
            recover_snapshot(source, destination, runs_dir=self.root.parent, source_runs=[self.root.name])
        self.assertFalse(destination.exists())
        self.assertFalse(destination.with_suffix('.manifest.json').exists())

    def run_planner_context(self, *, include_exact_ref=True, receipt_physics_start=500):
        pins = {key: key + '_sample' for key in ('body', 'cameras', 'execution', 'planner')}
        self.session.dependencies = pins
        configuration = {'dependencies': pins}
        self.session.body_prior = {**self.session.evidence('known_config', configuration), 'data': configuration}
        tools = [*responses.TOOLS, {'type': 'function', 'function': {
            'name': 'move_eef', 'description': 'Move to a target',
            'parameters': {'type': 'object', 'properties': {'goal': {'type': 'number'}}},
        }}]
        rejected_arguments = {'goal': 1}
        accepted_arguments = {'goal': 2}
        replies = [('move_eef', rejected_arguments), ('move_eef', accepted_arguments),
                   ('report', {'note': 'The edge moved into view.'})]

        def provider(request):
            result = responses.ResponsesTests.answer(self, request).json()
            tool, arguments = replies[len(self.requests) - 1]
            result['output'][-1]['content'][0]['text'] = json.dumps({
                'tool': tool, 'arguments_json': json.dumps(arguments),
            })
            return httpx.Response(200, json=result)

        actor = self.client(provider)
        before = self.observation(env_step=5, capture_timing={'physics_step_after': 500},
                                  dependencies=pins)
        rejected = self.turn(actor, tools)
        self.session.evidence('policy_decision', {'tool': 'move_eef', 'call_id': rejected,
            'observation_id': before['id'], 'arguments': rejected_arguments})
        failure = self.session.evidence('planning_result', {'before_observation_id': before['id'],
            'dependencies': pins, 'status': 'Fail', 'path_returned': False, 'executed_actions': 0})
        material = failure['id'] if include_exact_ref else failure['id'] + 'extra'
        self.messages[-1]['content'] = f'Planner did not return a path. Planning evidence: {material}.'
        action = self.turn(actor, tools)
        self.session.evidence('policy_decision', {'tool': 'move_eef', 'call_id': action,
            'observation_id': before['id'], 'arguments': accepted_arguments})
        receipt = self.session.evidence('receipt', {'call_id': action, 'before_observation': before['id'],
            'execution': 'partial', 'executed_actions': 3, 'env_start': 5, 'env_end': 8,
            'physics_start': receipt_physics_start, 'dependencies': pins})
        self.observation(after_receipt=receipt['id'])
        self.turn(actor, tools)
        end = self.session.evidence('public_boundary', {})
        return pins, before, rejected, failure, action, receipt, end

    def test_public_planner_feedback_requires_exact_native_delivery_and_follows_same_state_receipt(self):
        pins, before, rejected, failure, action, receipt, end = self.run_planner_context()
        records = collect(self.root, through=end['sequence'])
        result = read(records, receipt['id'])
        feedback = result['prior_planner_feedback']
        self.assertEqual(feedback['observation'], before['id'])
        self.assertEqual(result['actor_words'][0]['words'], {'note': 'The edge moved into view.'})
        record, = feedback['records']
        self.assertEqual((record['event'], record['event_sha256'], record['result']),
                         (failure['id'], failure['sha256'], 'no_usable_planner_path'))
        self.assertEqual((record['planning_attempt'], record['receiving_attempt']), (rejected, action))
        original = {key: value for key, value in result.items() if key != 'prior_planner_feedback'}
        self.assertEqual(read(records, receipt['id'], byte_limit=size(original)), original)

        self.session.task_specification = self.session.evidence('task_specification', {
            'contract_id': 'original_contract', 'instruction': self.session.task_instruction,
        })
        archive(self.session, {}, env_steps=8, env_limit=50)
        frontier = self.session.source_frontier()
        self.assertEqual(read_archived(self.store, frontier, receipt['id']), result)

        receiver = MemorySession(RunTrace(self.root.parent / 'next_episode', {}), self.store,
            task='synthetic', dependencies=pins, retrieval_index=OfflineIndex(),
            retrieve_actor_observations=True)
        receiver.task_specification = receiver.evidence('task_specification', {
            'contract_id': 'original_contract', 'instruction': self.session.task_instruction,
        })
        packet, _ = read_experience(receiver, level='episode', ids=[self.root.name],
                                    question='Did the edge move into view?')
        self.assertEqual(packet['original_actor_observation']['prior_planner_feedback'], feedback)
        self.assertNotIn(failure['id'], receiver.allowed)

    def test_does_not_archive_a_planner_reference_missing_from_the_native_tool_result(self):
        *_, receipt, end = self.run_planner_context(include_exact_ref=False)
        record = collect(self.root, through=end['sequence'])[receipt['id']]
        self.assertNotIn('prior_planner_feedback', record)

    def test_does_not_bind_planner_feedback_after_physics_advances_without_a_new_actor_image(self):
        *_, receipt, end = self.run_planner_context(receipt_physics_start=501)
        record = collect(self.root, through=end['sequence'])[receipt['id']]
        self.assertNotIn('prior_planner_feedback', record)

    def test_archives_one_receipt_and_original_words_at_two_verified_native_inputs(self):
        before, receipt, after, first_note, midway, end = self.run_context()
        records = collect(self.root, through=end['sequence'])
        result = read(records, receipt['id'])
        self.assertEqual((result['before'], result['execution'], result['executed_controls']),
                         (before['id'], 'partial', 3))
        self.assertEqual([word['observation'] for word in result['actor_words']], [after['id']] * 2)
        self.assertEqual([word['views'][0]['delivered_in_attempt'] for word in result['actor_words']],
                         [first_note] * 2)
        self.assertEqual(result['actor_words'][0]['words']['uncertainty'], 'One edge is occluded.')
        self.assertEqual(len(collect(self.root, through=midway['sequence'])[receipt['id']]['actor_words']), 1)
        self.assertIsNone(read(records, receipt['id'], byte_limit=10))
        self.assertNotIn('env_end', json.dumps(result))

    def test_compaction_interrupts_any_claim_about_retained_rgb(self):
        _, _, _, _, _, end = self.run_context(compact_at=2)
        self.assertEqual(collect(self.root, through=end['sequence']), {})

    def test_separates_the_decision_view_from_a_fresher_pre_execution_observation(self):
        decision_view, receipt, _, _, _, end = self.run_context(fresh_execution_observation=True)
        record = collect(self.root, through=end['sequence'])[receipt['id']]
        self.assertEqual(record['before'], self.store.evidence_payload(receipt['id'])['before_observation'])
        self.assertNotEqual(record['before'], decision_view['id'])
        self.assertEqual(record['action_observation'], decision_view['id'])
        self.assertEqual(record['action_observation_sha256'], decision_view['sha256'])

    def test_seal_carries_actor_words_and_the_terminal_reader_grants_no_raw_authority(self):
        _, receipt, _, _, _, end = self.run_context()
        expected = read(collect(self.root, through=end['sequence']), receipt['id'])
        raw_frame = self.trace.event('execution_frame', {'body': 'frame outside actor view'},
                                     visibility='recorded_not_exposed')
        self.store.register(raw_frame, {'body': 'frame outside actor view'})
        archive(self.session, {}, env_steps=8, env_limit=50)
        self.assertNotIn('read_actor_observations', {tool['function']['name'] for tool in manager_tools()})
        manager = ScriptedManager([
            ('read_actor_observations', {'receipt': receipt['id']}),
            ('publish_materials', {'expected_version': 0, 'answer': 'Recorded wording was read.'}),
        ])
        self.session.attach_manager(manager)
        result = self.session.manager.run('Read original wording for this receipt.', 'learn')
        self.assertEqual(result['status'], 'PASS')
        self.assertNotIn('The object looks offset', json.dumps(manager.inputs[0]))
        delivered = json.loads(manager.inputs[1][-1]['content'])
        self.assertEqual(delivered, expected)
        self.assertEqual(self.session.manager.allowed, set())
        self.assertEqual(self.store.revision, 0)

        snapshot = self.root / 'final_memory.sqlite'
        self.store.freeze(snapshot)
        with closing(MemoryStore.fork_snapshot(snapshot, self.root / 'successor.sqlite')[0]) as successor:
            frontier = self.session.source_frontier()
            self.assertEqual(read_archived(successor, frontier, receipt['id']), expected)
            unavailable = read_archived(successor, {self.root.name: end['sequence']}, receipt['id'])
            self.assertEqual(unavailable['status'], 'unavailable')
            attempts = [note['native_attempt'] for note in expected['actor_words']]
            singles = [read_archived(successor, frontier, receipt['id'], native_attempt=attempt)
                       for attempt in attempts]
            limit = max(map(size, singles))
            navigation = read_archived(successor, frontier, receipt['id'], byte_limit=limit)
            self.assertEqual(navigation['native_attempts'], attempts)
            self.assertEqual(read_archived(successor, frontier, receipt['id'],
                                           native_attempt=attempts[0], byte_limit=limit), singles[0])

    def test_changed_native_input_and_private_boundary_cannot_authorize_words(self):
        _, _, _, first_note, _, end = self.run_context()
        prompt = self.root / 'api' / first_note / 'input' / 'prompt.txt'
        prompt.write_bytes(prompt.read_bytes() + b' ')
        self.assertEqual(collect(self.root, through=end['sequence']), {})
        self.trace.event('private_result', {}, visibility='private')
        with self.assertRaises(ValueError):
            collect(self.root, through=end['sequence'] + 1)

    def test_next_policy_reads_the_selected_record_and_the_automatic_original_answer(self):
        pins = {key: key + '_sample' for key in ('body', 'cameras', 'execution', 'planner')}
        self.session.dependencies = pins
        self.session.evidence('known_config', {})
        self.session.task_specification = self.session.evidence(
            'task_specification', {'contract_id': 'original_contract', 'instruction': self.session.task_instruction},
        )
        _, receipt, _, first_note, _, _ = self.run_context()
        archive(self.session, {}, env_steps=8, env_limit=50)
        receiving = MemorySession(
            RunTrace(self.root.parent / 'next_episode', {}), self.store, task='synthetic',
            dependencies=pins, retrieval_index=OfflineIndex(), retrieve_actor_observations=True,
        )
        receiving.task_specification = receiving.evidence(
            'task_specification', {'contract_id': 'original_contract', 'instruction': self.session.task_instruction},
        )
        question = 'Did the object look offset?'
        query = {'level': 'episode', 'ids': [self.root.name], 'question': question}
        observed, _ = read_experience(receiving, **query)
        words = observed.pop('original_actor_observation')
        self.assertEqual((words['source_episode'], words['receipt']), (self.root.name, receipt['id']))
        self.assertEqual(words['original_attempt'], first_note)
        self.assertEqual(words['words']['uncertainty'], 'One edge is occluded.')
        self.assertNotIn(receipt['id'], receiving.allowed)

        receiving.retrieve_actor_observations = False
        standard, _ = read_experience(receiving, **query)
        self.assertEqual({key: val for key, val in observed.items() if key != 'read_handle'},
                         {key: val for key, val in standard.items() if key != 'read_handle'})
        receiving.retrieve_actor_observations = True
        question_args = {'level': 'case', 'question': question}
        unrequested, _ = read_experience(receiving, **question_args)
        self.assertNotIn('original_actor_observation', unrequested)
        ordinary = json.loads(receiving.query_experience(question_args))
        self.assertEqual((ordinary['status'], ordinary['records']), ('no_match', []))
        self.assertEqual(ordinary['original_actor_observation'], words)
        filtered = json.loads(receiving.query_experience({**question_args, 'conditions': {'side': 'left'}}))
        self.assertNotIn('original_actor_observation', filtered)
        self.assertNotIn(receipt['id'], receiving.allowed)

        current = receiving.evidence('observation', {})
        receiving.current_observation = current
        basis = {'witness_id': receipt['id'], 'view': ACTOR_OBSERVATION_VIEW,
                 'observed': 'One edge is occluded.', 'changed_choice': True}
        query_turn = ActorTurn(attempt='read_case', session='native_session', input_sha256='query_sha',
                               tool='query_experience', arguments=question_args, conversation=(), observation=current['id'])

        def declares(packet):
            decision = ActorTurn(attempt='act', session=query_turn.session, input_sha256='action_sha', tool='move_eef',
                                 arguments={BASIS: basis}, observation=current['id'],
                                 conversation=({'role': 'tool', 'tool_call_id': query_turn.attempt,
                                                'content': json.dumps(packet)},))
            with patch('snowball.experience.witness_attribution.accepted_actor_context',
                       return_value=(query_turn, decision)):
                return record_attribution(receiving, basis, 'move_eef', 'act', None)

        link = declares(ordinary)
        self.assertEqual(link['native_attempt_id'], 'act')
        changed = {**ordinary, 'original_actor_observation': {**words, 'words': {'note': 'Edited'}}}
        self.assertIsNone(declares(changed))
        receiving.dependencies['execution'] = 'different_execution'
        self.assertIsNone(declares(ordinary))
        receiving.dependencies = pins.copy()

        receiving.queue_next_experience(question, wait_for_motion=False)
        automatic = receiving._automatic_experience()['automatic_experience']
        self.assertEqual(automatic['original_actor_observation'], words)
        receiving.note_automatic_delivery(policy_call_index=1, native_attempt_id='sample', delivery={
            'native_attempt_id': 'sample',
            'automatic_experience_sha256': sha256(json.dumps(automatic, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
            'input_sha256': 'native_input',
        })
        event = receiving.trace.root / 'events' / f'e{receiving.trace.sequence:06d}.json'
        delivery = json.loads(event.read_bytes())['payload']['original_actor_observation']
        self.assertEqual((delivery['receipt'], delivery['original_attempt']), (receipt['id'], first_note))

        # The first K statement and the handle for remaining candidates stay complete.
        knowledge = {'status': 'records_found', 'more_available': True, 'candidate_continuation': 'a' * 32,
                     'records': [{'id': 'K', 'revision': 1, 'statement_complete': True, 'text': 'x' * 5460}]}
        receiving.queue_next_experience(question, wait_for_motion=False)
        result = automatic_experience(
            receiving, read_experience=lambda *args, **kwargs: (knowledge, []),
        )['automatic_experience']
        pointer = result['original_actor_observation_continuation']
        self.assertEqual(result['answer'], knowledge)
        self.assertLess(size(result), 6145)
        receiving.note_automatic_delivery(policy_call_index=2, native_attempt_id='pointer_sample', delivery={
            'native_attempt_id': 'pointer_sample',
            'automatic_experience_sha256': sha256(json.dumps(result, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
            'input_sha256': 'native_pointer_input',
        })
        event = receiving.trace.root / 'events' / f'e{receiving.trace.sequence:06d}.json'
        delivery = json.loads(event.read_bytes())['payload']
        self.assertNotIn('original_actor_observation', delivery)
        self.assertEqual(delivery['original_actor_observation_navigation']['continuation_sha256'],
                         sha256(pointer.encode()).hexdigest())
        self.assertEqual(json.loads(receiving.query_experience({'continuation': pointer}))['original_actor_observation'], words)

        ordinary_bytes = size({key: value for key, value in result.items()
                               if key != 'original_actor_observation_continuation'})
        knowledge['records'][0]['text'] += 'x' * (6144 - ordinary_bytes - 40)
        receiving.queue_next_experience(question, wait_for_motion=False)
        result = automatic_experience(
            receiving, read_experience=lambda *args, **kwargs: (knowledge, []),
        )['automatic_experience']
        self.assertEqual(result['answer'], knowledge)
        self.assertNotIn('original_actor_observation_continuation', result)
        self.assertNotIn('original_actor_observation', result)

        frontier = receiving.source_frontier()
        self.assertEqual(add_original_observation(receiving, standard, question,
                         budget_bytes=size(standard), frontier=frontier), standard)
        budget = size(standard) + 260
        paged, _ = read_experience(receiving, **query, budget_bytes=budget)
        continuation = paged.pop('original_actor_observation_navigation')['continuation']
        paged.pop('read_handle')
        ordinary = {key: value for key, value in standard.items() if key != 'read_handle'}
        self.assertEqual(paged, ordinary)
        restored = json.loads(receiving.query_experience({'continuation': continuation}))
        self.assertEqual(restored['original_actor_observation'], words)
        self.assertLessEqual(size(restored), 6000)
        self.assertNotIn(receipt['id'], receiving.allowed)
        for options in (
            {'reader_owner': 'manager:' + receiving.episode},
            {'frontier': {self.root.name: receipt['sequence']}},
            {'conditions': {'object': 'new claim'}},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                read_experience(receiving, continuation=continuation, **options)
        self.assertEqual(add_original_observation(receiving, standard, question,
                         budget_bytes=6000, frontier={self.root.name: receipt['sequence']}), standard)
        receiving.dependencies = {**pins, 'body': 'different_body'}
        with self.assertRaisesRegex(ValueError, 'current source scope'):
            read_experience(receiving, continuation=continuation)
        self.assertEqual(add_original_observation(receiving, standard, question,
                         budget_bytes=6000, frontier=frontier), standard)

    def _continuation_scene(self, *, unresolved=False, include_ref=True):
        pins = {key: key + '_sample' for key in ('body', 'cameras', 'execution', 'planner')}
        self.session.dependencies = pins
        config = {'dependencies': pins}
        self.session.body_prior = {**self.session.evidence('known_config', config), 'data': config}
        self.session.actor_continuations = True
        self.session.task_specification = self.session.evidence('task_specification', {
            'contract_id': 'original_contract', 'instruction': self.session.task_instruction,
        })
        tools = [*responses.TOOLS, {'type': 'function', 'function': {
            'name': 'move_eef', 'description': 'Request an executed interval',
            'parameters': {'type': 'object'},
        }}]
        proposals = [
            ('move_eef', {'target': 1}),
            ('move_eef', {'target': 2, 'note': 'The blue marker stayed offset.'}),
            ('move_eef', {'target': 3}),
            ('move_eef', {'target': 4, 'note': 'The marker now touches the edge.'}),
            ('report', {'note': 'The marker slid away from the edge.'}),
        ]

        def provider(request):
            result = responses.ResponsesTests.answer(self, request).json()
            tool, arguments = proposals[len(self.requests) - 1]
            result['output'][-1]['content'][0]['text'] = json.dumps({
                'tool': tool, 'arguments_json': json.dumps(arguments),
            })
            return httpx.Response(200, json=result)

        # The release fixture has five valid native replies. Give this role
        # five host slots without affecting the shared Responses fixture.
        from snowball.budget import CallBudget
        from snowball.transport.openai_responses import OpenAIResponsesClient

        http = httpx.Client(transport=httpx.MockTransport(provider))
        self.addCleanup(http.close)
        actor = OpenAIResponsesClient(self.root, settings=responses.SETTINGS['primary'],
            role='policy', budget=CallBudget(self.root/'fixture_allowance.jsonl', 5), http=http)
        frame = self.observation()
        initial = self.turn(actor, tools)

        def move(attempt, before, start, count, **extra):
            return self.session.evidence('receipt', {'call_id': attempt, 'before_observation': before['id'],
                'execution': 'complete', 'executed_actions': count, 'env_start': start,
                'env_end': start + count, **extra})

        first = move(initial, frame, 0, 2)
        next_frame = self.observation(after_receipt=first['id'])
        note_attempt = self.turn(actor, tools)
        self.session.evidence('policy_decision', {'tool': 'move_eef', 'call_id': note_attempt,
            'observation_id': next_frame['id'], 'arguments': proposals[1][1]})
        rejection = self.session.evidence('planning_result', {'before_observation_id': next_frame['id'],
            'status': 'Fail', 'path_returned': False, 'executed_actions': 0})
        if include_ref:
            self.messages[-1]['content'] = 'Public planner result ' + rejection['id']
        action = self.turn(actor, tools)
        failure = {'execution': 'outcome_unknown', 'unknown_command': {'status': 'unresolved'}} if unresolved else {}
        second = move(action, next_frame, 2, 4, **failure)
        second_frame = self.observation(after_receipt=second['id'])
        successor = self.turn(actor, tools)
        third = move(successor, second_frame, 6, 3)
        last_frame = self.observation(after_receipt=third['id'])
        last_author = self.turn(actor, tools)
        end = self.session.evidence('public_boundary', {})
        return (pins, first, note_attempt, rejection, second, second_frame, successor, third, last_frame,
                last_author, end)

    def test_continuation_is_sealed_and_retrieved_through_normal_actor_and_manager_tools(self):
        (pins, first, note, rejection, second, second_frame, successor, third, last_frame, last_author,
         end) = self._continuation_scene()
        suffix = lambda ref: ref['id'].rsplit(':', 1)[-1]
        archive(self.session, {}, env_steps=9, env_limit=50)
        snapshot = self.root / 'final_memory.sqlite'
        self.store.freeze(snapshot)
        with closing(MemoryStore.fork_snapshot(snapshot, self.root / 'successor.sqlite')[0]) as store:
            receiving = MemorySession(RunTrace(self.root.parent/'receiver', {}), store, task='synthetic',
                dependencies=pins, retrieval_index=OfflineIndex(), retrieve_actor_observations=True,
                actor_continuations=True)
            receiving.task_specification = receiving.evidence('task_specification', {
                'contract_id': 'original_contract', 'instruction': self.session.task_instruction,
            })
            frontier = receiving.source_frontier()
            old = read_archived(store, frontier, first['id'], native_attempt=note)
            readout = read_archived(store, frontier, first['id'], native_attempt=note, include_continuation=True)
            window = readout.pop('checked_continuation')
            self.assertEqual(readout, old)
            self.assertEqual(window['motions'], [
                [[suffix(rejection)], 0],
                [suffix(second), 4, suffix(second_frame), successor, {'note': 'The marker now touches the edge.'}],
                [suffix(third), 3, suffix(last_frame), last_author, {'note': 'The marker slid away from the edge.'}],
            ])
            self.assertEqual(read_archived(store, frontier, first['id'], native_attempt=note, byte_limit=size(old),
                include_continuation=True), old)
            self.assertEqual(read_archived(store, {self.root.name: end['sequence']}, first['id'], native_attempt=note,
                include_continuation=True)['status'], 'unavailable')

            query = {'level': 'episode', 'ids': [self.root.name], 'question': 'Did the blue marker stay offset?'}
            reply = json.loads(receiving.query_experience(query))
            self.assertEqual(reply.pop('checked_continuation'), window)
            self.assertEqual(reply['original_actor_observation']['original_attempt'], note)
            receiving.queue_next_experience(query['question'], wait_for_motion=False)
            auto = receiving._automatic_experience()['automatic_experience']
            self.assertEqual(auto['checked_continuation'], window)
            receiving.note_automatic_delivery(policy_call_index=1, native_attempt_id='fixture', delivery={
                'native_attempt_id': 'fixture', 'input_sha256': 'input-fixture',
                'automatic_experience_sha256': sha256(json.dumps(auto, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
            })
            delivered = json.loads((receiving.trace.root/'events'/f'e{receiving.trace.sequence:06d}.json').read_text())
            self.assertEqual(delivered['payload']['continuation_rows'], 3)
            receiving.actor_continuations = False
            prior = json.loads(receiving.query_experience(query))
            self.assertEqual({k:v for k,v in reply.items() if k != 'read_handle'},
                             {k:v for k,v in prior.items() if k != 'read_handle'})
            self.session.attach_manager(ScriptedManager([
                ('read_actor_observations', {'receipt': first['id'], 'native_attempt': note}),
                ('publish_materials', {'expected_version':0, 'answer':'Read the known public witnesses.'}),
            ]))
            result = self.session.manager.run('Read the selected public author judgment.', 'learn')
            self.assertEqual(result['status'], 'PASS')
            manager_input = self.session.manager.client.inputs[1][-1]['content']
            self.assertEqual(json.loads(manager_input)['checked_continuation'], window)
            self.assertEqual(self.session.manager.allowed, set())
            self.assertNotIn(second['id'], receiving.allowed)

    def test_continuation_does_not_cross_an_unresolved_execution(self):
        (_, first, note, rejection, _, _, _, _, _, _, end) = self._continuation_scene(unresolved=True)
        records = collect(self.root, through=end['sequence'], continuations=True)
        rows = records[first['id']]['continuations'][note]['motions']
        self.assertEqual(rows, [[[rejection['id'].rsplit(':', 1)[-1]], 0]])

    def test_alternate_case_observation_requires_a_complete_scoped_reply(self):
        pins, first, _, _, second, _, author, _, _, _, _ = self._continuation_scene()
        archive(self.session, {}, env_steps=9, env_limit=50)
        receiving = MemorySession(RunTrace(self.root.parent / 'receiver', {}), self.store,
            task='synthetic', dependencies=pins, retrieval_index=OfflineIndex(),
            retrieve_actor_observations=True, actor_continuations=True)
        receiving.task_specification = receiving.evidence('task_specification', {
            'contract_id': 'original_contract', 'instruction': self.session.task_instruction,
        })
        args = {'level': 'case', 'question': 'What did the marker look like when offset or near the edge?'}
        key = 'alternate_actor_observation'
        standard = json.loads(receiving.query_experience(args))
        self.assertEqual(standard['original_actor_observation']['receipt'], first['id'])

        receiving.case_alternate_observation = True
        packet = json.loads(receiving.query_experience(args))
        alternate = packet[key]['original_actor_observation']
        self.assertEqual((alternate['receipt'], alternate['original_attempt']), (second['id'], author))
        self.assertTrue(packet[key]['checked_continuation']['motions'])
        self.assertEqual({k:v for k,v in packet.items() if k not in (key, 'read_handle')},
                         {k:v for k,v in standard.items() if k != 'read_handle'})
        fitted, _ = read_experience(receiving, **args, _actor_case_read=True, budget_bytes=size(standard))
        self.assertNotIn(key, fitted)
        self.assertNotIn(second['id'], receiving.allowed)
        filtered = json.loads(receiving.query_experience({**args, 'conditions': {'side': 'left'}}))
        self.assertNotIn(key, filtered)

        current = receiving.evidence('observation', {})
        receiving.current_observation = current
        basis = {'witness_id': second['id'], 'view': ACTOR_OBSERVATION_VIEW,
                 'observed': 'The marker now touches the edge.', 'changed_choice': True}
        query = ActorTurn('read', 'native_session', 'read_digest', (), 'query_experience', args, current['id'])

        def declare(reply):
            decision = ActorTurn('decide', query.session, 'decision_digest',
                ({'role': 'tool', 'tool_call_id': query.attempt, 'content': json.dumps(reply)},),
                'move_eef', {BASIS: basis}, current['id'])
            with patch('snowball.experience.witness_attribution.accepted_actor_context',
                       return_value=(query, decision)):
                return record_attribution(receiving, basis, 'move_eef', decision.attempt, None)

        self.assertIsNotNone(declare(packet))
        self.assertIsNone(declare(standard))
        replaced = {**packet, key: {'original_actor_observation': {**alternate, 'words': {'note': 'Edited'}}}}
        self.assertIsNone(declare(replaced))

    def test_continuation_omits_an_unconfirmed_rejection_and_keeps_real_motion(self):
        (_, first, note, _, second, _, _, third, _, _, end) = self._continuation_scene(include_ref=False)
        records = collect(self.root, through=end['sequence'], continuations=True)
        rows = records[first['id']]['continuations'][note]['motions']
        self.assertEqual([row[:2] for row in rows], [
            [second['id'].rsplit(':', 1)[-1], 4], [third['id'].rsplit(':', 1)[-1], 3],
        ])
