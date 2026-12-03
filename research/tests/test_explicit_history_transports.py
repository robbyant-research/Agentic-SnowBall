"""The two image-capable explicit-history formats share one verified host boundary."""

import base64
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx

from snowball.budget import CallBudget
from snowball.experience.assessment import _finish_reply
from snowball.management.archived_request import audit_request
from snowball.media import rgb_parts
from snowball.model_accounting import archived_attempts, attempt_archive
from snowball.native_usage import observed_total, reported_total
from snowball.trace import RunTrace
from snowball.transport.accepted_actor_inputs import accepted_actor_inputs
from snowball.transport.actor_context import accepted_actor_context
from snowball.transport.chat_wire import OMITTED_IMAGE_TEXT, compact_host_json
from snowball.transport.configure import configure_models
from snowball.transport.explicit_history import ExplicitHistoryClient
from snowball.transport.history_archive import verified_history_inputs
from snowball.transport.providers import credential_variables, make_client, model_settings
from snowball.transport.structured_reply import HistoryTransportFailure, encode_request


BACKENDS = ('chat_completions', 'anthropic_messages')
TOOLS = [{'type': 'function', 'function': {
    'name': 'finish_task', 'description': 'Evaluate the supplied synthetic record',
    'parameters': {'type': 'object', 'properties': {'color': {'type': 'string'}}},
}}]
VISIBLE = ' {"tool": "finish_task", "arguments_json": "{\\"color\\":\\"blue\\"}"} '
JPEG = b'\xff\xd8\xff\xd9'


def draft(backend):
    if backend == 'chat_completions':
        role = {'model': 'actor-fixture', 'effort': 'medium', 'api': {
            'base_url': 'https://chat.example/v1', 'credential_env': 'EXAMPLE_GATEWAY_KEY',
            'reported_model': 'gateway/actor-fixture',
        }}
    else:
        role = {'model': 'claude-fixture', 'effort': 'medium'}
    return {'model_transport': backend, 'primary': role, 'manager': role}


def rgb_message(observation, jpeg=JPEG):
    digest = hashlib.sha256(jpeg).hexdigest()
    identity = {'camera': 'head', 'observation_id': observation,
                'temporal_role': 'new_observation', 'source_RGB_sha256': digest, 'sha256': digest}
    context = json.dumps({'current_observation_id': observation})
    return {'role': 'user', 'content': [
        {'type': 'text', 'text': f'Image\n<SNOWBALL_CONTEXT>\n{context}\n</SNOWBALL_CONTEXT>'},
        {'type': 'text', 'text': 'RGB_REFERENCE ' + json.dumps(identity)},
        {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode()}},
    ]}


def native_reply(backend, model, number):
    if backend == 'chat_completions':
        return {'id': f'chatcmpl-test-{number}', 'model': model, 'object': 'chat.completion',
                'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {
                    'role': 'assistant', 'content': VISIBLE, 'reasoning_content': 'private trace',
                }}],
                'usage': {'prompt_tokens': 20, 'completion_tokens': 12, 'total_tokens': 32,
                          'prompt_tokens_details': {'cached_tokens': 3},
                          'completion_tokens_details': {'reasoning_tokens': 5}}}
    return {'id': f'msg_test_{number}', 'model': model, 'type': 'message', 'role': 'assistant',
            'stop_reason': 'end_turn',
            'content': [{'type': 'thinking', 'thinking': 'private trace'},
                        {'type': 'text', 'text': VISIBLE}],
            'usage': {'input_tokens': 10, 'cache_read_input_tokens': 3, 'cache_creation_input_tokens': 7,
                      'output_tokens': 12, 'output_tokens_details': {'thinking_tokens': 5}}}


def append_receipt(conversation, reply, content='Public fixture result'):
    message = reply['choices'][0]['message']
    attempt = message['tool_calls'][0]['id']
    conversation.extend([message, {'role': 'tool', 'tool_call_id': attempt, 'content': content}])
    return attempt


def native_function_reply(reply, *, id_prefix='call_'):
    choice, = reply['choices']
    choice['finish_reason'] = 'tool_calls'
    choice['message'].update(content=None, tool_calls=[{
        'id': id_prefix + reply['id'].rsplit('-', 1)[-1], 'type': 'function',
        'function': {'name': 'finish_task', 'arguments': json.dumps({'color': 'blue "quoted" \\'})},
    }])
    return reply


def chat_stream_reply(model, number, *, transform=None, before_more=None):
    base = {'id': f'chatcmpl-test-{number}', 'model': model, 'object': 'chat.completion.chunk'}
    choice = {'index': 0, 'finish_reason': None}
    usage = native_reply('chat_completions', model, number)['usage']
    chunks = [
        {**base, 'choices': [{**choice, 'delta': {'role': 'assistant', 'reasoning_content': 'private trace'}}]},
        {**base, 'choices': [{**choice, 'delta': {'content': VISIBLE[:20]}}]},
        {**base, 'choices': [{**choice, 'delta': {'content': VISIBLE[20:]}}]},
        {**base, 'choices': [{**choice, 'delta': {}, 'finish_reason': 'stop'}]},
        {**base, 'choices': [], 'usage': usage},
        '[DONE]',
    ]
    if transform:
        chunks = transform(chunks)

    class Stream(httpx.SyncByteStream):
        def __iter__(self):
            for index, chunk in enumerate(chunks):
                if index == 1 and before_more:
                    before_more()
                data = json.dumps(chunk) if isinstance(chunk, dict) else chunk
                yield f'data: {data}\r\n\r\n'.encode()

    return httpx.Response(200, headers={'Content-Type': 'text/event-stream; charset=utf-8',
                                      'x-request-id': f'req-{number}'}, stream=Stream())


def native_chat_stream_reply(reply, *, transform=None, before_more=None):
    number = int(reply['id'].rsplit('-', 1)[1])
    message = native_function_reply(reply)['choices'][0]['message']
    call, = message['tool_calls']
    arguments = call['function']['arguments']
    first = {'index': 0, 'id': call['id'], 'type': 'function',
             'function': {'name': 'finish_', 'arguments': arguments[:8]}}
    remainder = {'index': 0, 'function': {'name': 'task', 'arguments': arguments[8:]}}

    def native_chunks(chunks):
        for offset, delta in ((1, first), (2, remainder)):
            chunks[offset]['choices'][0]['delta'] = {'tool_calls': [delta]}
        chunks[3]['choices'][0]['finish_reason'] = 'tool_calls'
        return transform(chunks) if transform else chunks

    return chat_stream_reply(reply['model'], number, transform=native_chunks, before_more=before_more)


class ExplicitHistoryTransportTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)

    def client(self, backend, name='run', *, role='policy', handler=None, timeout=600, **overrides):
        root = self.base / name / backend
        root.mkdir(parents=True)
        (root/'manifest.json').write_text(json.dumps({'transport': backend}))
        requests = []
        settings = replace(model_settings(draft(backend))['primary'], **overrides)

        def answer(request):
            requests.append(request)
            match = settings.reported_model or settings.model
            return (handler(request, native_reply(backend, match, len(requests))) if handler else
                    httpx.Response(200, json=native_reply(backend, match, len(requests))))

        http = httpx.Client(transport=httpx.MockTransport(answer))
        self.addCleanup(http.close)
        return ExplicitHistoryClient(root, settings=settings, role=role,
                                     budget=CallBudget(root/'budget.jsonl', 4), timeout=timeout, http=http), requests

    def test_messages_manager_archive_verifies_exact_public_tool_result(self):
        backend = 'anthropic_messages'
        manager, requests = self.client(backend, role='manager')
        trace = RunTrace(self.base / 'episode', {'manager_transport': backend})
        question = {'purpose': 'review', 'question': 'Assess the supplied record'}
        request = trace.event('management_request', question)['id']
        manager.complete([{'role': 'user', 'content': json.dumps(question)}], TOOLS)
        attempt = manager.last_attempt_id
        trace.event('manager_tool_result', {
            'request': request, 'native_call_id': attempt, 'tool': 'finish_task',
            'arguments': {'color': 'blue'}, 'result': {'status': 'PASS'},
        })
        audit = audit_request(trace.root, request, management_dir=manager.root)
        turn, = audit['turns']
        self.assertEqual((audit['transport'], turn['attempt'], turn['response_id']),
                         (backend, attempt, 'msg_test_1'))
        self.assertTrue(turn['public_tool_result'])
        self.assertEqual(audit['confirmed_publications'], [])
        self.assertEqual(len(requests), 1)

    def test_native_chat_receipts_bind_provider_ids_and_replay_with_image_cutoff(self):
        def answer(request, reply):
            prefix = 'sg_call_' if reply['id'].endswith('-1') else 'call_'
            return httpx.Response(200, json=native_function_reply(reply, id_prefix=prefix))

        actor, requests = self.client(
            'chat_completions', native_tool_calls=True, prune_old_images_to_fit=True,
            max_request_bytes=100_000, max_request_images=1,
            handler=answer,
        )
        messages = [{'role': 'system', 'content': 'Fixture rule'}, rgb_message('demo:e000001')]
        first = actor.complete(messages, TOOLS)
        result = 'Exact prior tool result "quoted"'
        original_attempt = append_receipt(messages, first, result)
        second_jpeg = b'\xff\xd8new\xff\xd9'
        messages.append(rgb_message('demo:e000002', second_jpeg))
        second = actor.complete(messages, TOOLS)
        parts = [{'type': 'text', 'text': 'Second public result'}]
        append_receipt(messages, second, parts)
        messages.append(rgb_message('demo:e000003', b'\xff\xd8third\xff\xd9'))
        actor.complete(messages, TOOLS)

        wires = [json.loads(request.content) for request in requests]
        self.assertTrue(all(wire['tools'] == TOOLS and 'response_format' not in wire for wire in wires))
        self.assertTrue(all('AVAILABLE HOST TOOLS' not in wire['messages'][0]['content'] for wire in wires))
        second_history = wires[1]['messages']
        self.assertEqual([entry['role'] for entry in second_history],
                         ['system', 'user', 'assistant', 'tool', 'user'])
        self.assertEqual(second_history[2]['tool_calls'][0]['id'], 'sg_call_1')
        self.assertEqual(second_history[3], {'role': 'tool', 'tool_call_id': 'sg_call_1', 'content': result})
        next_context = json.loads(second_history[4]['content'][0]['text'])
        self.assertEqual([entry['role'] for entry in next_context['conversation']], ['user'])
        self.assertEqual(wires[2]['messages'][-2],
                         {'role': 'tool', 'tool_call_id': 'call_2', 'content': json.dumps(parts)})

        verified = list(verified_history_inputs(actor.root, 'chat_completions'))
        self.assertEqual([turn[1].get('image_history_cutoff') for turn in verified], [0, 1, 2])
        self.assertEqual([turn[1]['session_turn'] for turn in verified], [1, 2, 3])
        self.assertEqual(verified[1][2]['conversation'][0]['tool_call_id'], original_attempt)
        self.assertEqual(verified[1][2]['conversation'][0]['content'], result)
        self.assertEqual(reported_total(actor.summary()), 96)
        for path in (actor.root/'chat').glob('*/*.json'):
            self.assertNotIn('private trace', path.read_text())
        original = actor.root/'chat'/original_attempt/'provider_public_response.json'
        original.write_text(original.read_text().replace('sg_call_1', 'call_unproven'))
        self.assertEqual(list(verified_history_inputs(actor.root, 'chat_completions')), [])

    def test_native_chat_rejects_ambiguous_or_invalid_replies_without_resend(self):
        invalid = {
            'multiple': lambda message: message['tool_calls'].append(message['tool_calls'][0]),
            'mixed_text': lambda message: message.update(content='another output'),
            'legacy': lambda message: message.update(function_call={'name': 'finish_task'}),
            'invalid_id': lambda message: message['tool_calls'][0].update(id='sg_call_1\n'),
            'invalid_arguments': lambda message: message['tool_calls'][0]['function'].update(arguments='{bad'),
            'duplicate_field': lambda message: message['tool_calls'][0]['function'].update(
                arguments='{"color":"blue","color":"red"}'
            ),
        }
        for scenario, corrupt in invalid.items():
            with self.subTest(scenario=scenario):
                def answer(request, reply):
                    native_function_reply(reply)
                    corrupt(reply['choices'][0]['message'])
                    return httpx.Response(200, json=reply)

                actor, requests = self.client('chat_completions', scenario, native_tool_calls=True, handler=answer)
                messages = [{'role': 'user', 'content': 'public value'}]
                for _ in range(2):
                    with self.assertRaises(HistoryTransportFailure):
                        actor.complete(messages, TOOLS)
                self.assertEqual(actor.budget.view()['used'], 1)
                self.assertEqual(len(requests), 1)
                row = json.loads(actor.ledger.read_text().splitlines()[-1])
                self.assertEqual((row['state'], row['response_id']), ('turn_rejected', 'chatcmpl-test-1'))
                self.assertEqual(list((actor.root/'chat').glob('*/host_reply_committed.json')), [])

    def test_native_chat_option_is_explicit_and_incompatible_with_streaming(self):
        config = draft('chat_completions')
        config['primary'] = {**config['primary'], 'api': {
            **config['primary']['api'], 'native_tool_calls': True,
        }}
        saved = configure_models(config)
        self.assertTrue(saved['primary']['api']['native_tool_calls'])
        self.assertFalse(model_settings(saved)['manager'].native_tool_calls)
        config['primary']['api']['inline_stream'] = True
        primary = model_settings(configure_models(config))['primary']
        self.assertTrue(primary.native_tool_calls)
        self.assertTrue(primary.inline_stream)

    def test_native_chat_stream_preserves_tool_identity_and_receipt_on_replay(self):
        def answer(request, reply):
            def check_acceptance():
                directory = actor.root/'chat'/request.headers['X-Client-Request-Id']
                proof = json.loads((directory/'provider_acceptance.json').read_bytes())
                self.assertEqual(proof['response_id'], reply['id'])
                self.assertFalse((directory/'host_reply_committed.json').exists())

            return native_chat_stream_reply(reply, before_more=check_acceptance)

        actor, requests = self.client(
            'chat_completions', inline_stream=True, native_tool_calls=True, handler=answer
        )
        messages = [{'role': 'system', 'content': 'Fixture rule'}, rgb_message('demo:e000001')]
        first = actor.complete(messages, TOOLS)
        arguments = first['choices'][0]['message']['tool_calls'][0]['function']['arguments']
        self.assertEqual(json.loads(arguments), {'color': 'blue "quoted" \\'})
        append_receipt(messages, first)
        actor.complete(messages, TOOLS)
        before, after = [json.loads(request.content) for request in requests]
        self.assertTrue(before['stream'])
        self.assertEqual(before['tools'], TOOLS)
        self.assertNotIn('response_format', before)
        self.assertEqual(after['messages'][2]['tool_calls'][0]['id'], 'call_1')
        self.assertEqual(after['messages'][3]['tool_call_id'], 'call_1')
        self.assertEqual(len(list(verified_history_inputs(actor.root, 'chat_completions'))), 2)
        self.assertEqual(reported_total(actor.summary()), 64)
        for path in (actor.root/'chat').glob('*/*.json'):
            self.assertNotIn('private trace', path.read_text())

    def test_native_chat_stream_keeps_the_bound_id_on_empty_continuation_ids(self):
        def gateway_chunks(chunks):
            start = chunks[1]['choices'][0]['delta']['tool_calls'][0]
            continuation = chunks[2]['choices'][0]['delta']['tool_calls'][0]
            start['function']['name'] += continuation['function']['name']
            continuation.update(id='', type='function')
            continuation['function']['name'] = ''
            return chunks

        def answer(_, reply):
            return native_chat_stream_reply(reply, transform=gateway_chunks)

        actor, requests = self.client('chat_completions', inline_stream=True,
                                       native_tool_calls=True, handler=answer)
        messages = [{'role': 'system', 'content': 'Fixture rule'}, rgb_message('demo:e000001')]
        first = actor.complete(messages, TOOLS)
        attempt = actor.last_attempt_id
        append_receipt(messages, first)
        actor.complete(messages, TOOLS)
        native, = json.loads(requests[-1].content)['messages'][2]['tool_calls']
        self.assertEqual(native['id'], 'call_1')
        self.assertEqual(json.loads(requests[-1].content)['messages'][3]['tool_call_id'], 'call_1')
        metadata = json.loads((actor.root/'chat'/attempt/'response_metadata.json').read_bytes())
        self.assertEqual(metadata['stream_diagnostics']['empty_function_id_placeholders'], 1)
        self.assertEqual(len(list(verified_history_inputs(actor.root, 'chat_completions'))), 2)

    def test_native_chat_stream_rejects_incomplete_or_mixed_function_without_host_commit(self):
        def change_call(chunks, *, offset=2, **change):
            chunks[offset]['choices'][0]['delta']['tool_calls'][0].update(change)
            return chunks

        def mix_text(chunks):
            chunks[2]['choices'][0]['delta']['content'] = 'Unexpected visible content'
            return chunks

        examples = (
            ('missing_done', 'missing_terminal_marker', lambda chunks: chunks[:-1]),
            ('empty_first_id', 'function_delta', lambda chunks: change_call(chunks, offset=1, id='')),
            ('changed_id', 'function_delta', lambda chunks: change_call(chunks, id='call_other')),
            ('second_index', 'function_delta', lambda chunks: change_call(chunks, index=1)),
            ('empty_continuation_type', 'function_delta', lambda chunks: change_call(chunks, type='')),
            ('invalid_arguments', 'host_tool_validation',
             lambda chunks: change_call(chunks, function={'name': 'task', 'arguments': 'x'})),
            ('mixed_text', 'host_tool_validation', mix_text),
        )
        for name, stage, change in examples:
            with self.subTest(name=name):
                def answer(_, reply):
                    return native_chat_stream_reply(reply, transform=change)

                actor, requests = self.client('chat_completions', name=name, inline_stream=True,
                                               native_tool_calls=True, handler=answer)
                messages = [{'role': 'system', 'content': 'Fixture rule'}, rgb_message('demo:e000001')]
                with self.assertRaises(HistoryTransportFailure):
                    actor.complete(messages, TOOLS)
                directory = actor.root/'chat'/actor.last_attempt_id
                self.assertTrue((directory/'provider_acceptance.json').exists())
                self.assertFalse((directory/'host_reply_committed.json').exists())
                diagnostics = json.loads((directory/'response_metadata.json').read_bytes())['stream_diagnostics']
                self.assertEqual(diagnostics['stage'], stage)
                with self.assertRaises(HistoryTransportFailure):
                    actor.complete(messages, TOOLS)
                self.assertEqual(len(requests), actor.budget.view()['used'])
                self.assertEqual(actor.budget.view()['used'], 1)

    def test_chat_stream_records_identity_before_content_and_replays_two_committed_turns(self):
        def respond(request, reply):
            attempt = request.headers['X-Client-Request-Id']

            def check_acceptance():
                proof = actor.root/'chat'/attempt/'provider_acceptance.json'
                self.assertEqual(json.loads(proof.read_bytes())['response_id'], reply['id'])
                self.assertFalse(proof.with_name('host_reply_committed.json').exists())

            return chat_stream_reply(reply['model'], len(requests), before_more=check_acceptance)

        actor, requests = self.client('chat_completions', inline_stream=True, handler=respond)
        messages = [{'role': 'system', 'content': 'Fixture rule'}, rgb_message('demo:e000001')]
        first = actor.complete(messages, TOOLS)
        append_receipt(messages, first)
        actor.complete(messages, TOOLS)
        wires = [json.loads(request.content) for request in requests]
        self.assertTrue(all(wire['stream'] and wire['stream_options']['include_usage'] for wire in wires))
        self.assertEqual(wires[0]['messages'][1], wires[1]['messages'][1])
        self.assertEqual(wires[1]['messages'][2]['content'], VISIBLE)
        self.assertEqual(len(list(verified_history_inputs(actor.root, 'chat_completions'))), 2)
        self.assertEqual(reported_total(actor.summary()), 64)
        for path in (actor.root/'chat').glob('*/*.json'):
            self.assertNotIn('private trace', path.read_text())

    def test_chat_stream_uncertain_finishes_keep_one_charge_and_no_host_reply(self):
        cases = (
            ('missing_done', 'missing_terminal_marker', lambda chunks: chunks[:-1]),
            ('mixed_id', 'response_identity',
             lambda chunks: [chunks[0], {**chunks[1], 'id': 'chatcmpl-mixed'}, *chunks[2:]]),
            ('content_after_stop', 'choice_delta', lambda chunks: [*chunks[:4], chunks[1], *chunks[4:]]),
            ('error_after_content', 'event_envelope', lambda chunks: [
                *chunks[:3], {'error': {'type': 'unknown'}}, *chunks[3:],
            ]),
            ('native_tool', 'choice_delta', lambda chunks: [
                chunks[0], {**chunks[1], 'choices': [{'index': 0, 'delta': {'tool_calls': [{'id': 'call-other'}]}}]},
                *chunks[2:],
            ]),
            ('malformed_json', 'event_json', lambda chunks: [chunks[0], 'private trace', *chunks[1:]]),
        )
        for name, stage, change in cases:
            with self.subTest(name=name):
                def respond(_, reply):
                    return chat_stream_reply(reply['model'], 1, transform=change)

                actor, requests = self.client('chat_completions', name=name, inline_stream=True, handler=respond)
                messages = [{'role': 'system', 'content': 'Fixture rule'}, rgb_message('demo:e000001')]
                with self.assertRaises(HistoryTransportFailure):
                    actor.complete(messages, TOOLS)
                folder = actor.root/'chat'/actor.last_attempt_id
                native = json.loads((folder/'response_metadata.json').read_bytes())
                self.assertEqual(native['state'], 'outcome_unknown')
                self.assertEqual(native['accepted_response_id'], 'chatcmpl-test-1')
                self.assertEqual(native['stream_diagnostics']['stage'], stage)
                self.assertFalse(native['stream_diagnostics']['terminal_marker'])
                self.assertNotIn('private trace', (folder/'response_metadata.json').read_text())
                self.assertFalse((folder/'host_reply_committed.json').exists())
                with self.assertRaises(HistoryTransportFailure):
                    actor.complete(messages, TOOLS)
                self.assertEqual(len(requests), actor.budget.view()['used'])
                self.assertEqual(actor.budget.view()['used'], 1)
                self.assertEqual(actor.summary()['outcome_unknown'], 1)

    def test_chat_stream_diagnostics_distinguish_empty_reply_from_http_failure(self):
        def empty_reply(_, reply):
            return chat_stream_reply(reply['model'], 1, transform=lambda chunks: [chunks[0], chunks[3], chunks[-1]])

        def gateway_error(_, reply):
            return httpx.Response(502, content=b'<html>private gateway body</html>')

        for name, answer, state in (
            ('empty_reply', empty_reply, 'turn_rejected'),
            ('gateway_error', gateway_error, 'outcome_unknown'),
        ):
            with self.subTest(name=name):
                actor, requests = self.client('chat_completions', name=name, inline_stream=True, handler=answer)
                messages = [{'role': 'system', 'content': 'Fixture rule'}, rgb_message('demo:e000001')]
                with self.assertRaises(HistoryTransportFailure):
                    actor.complete(messages, TOOLS)
                directory = actor.root/'chat'/actor.last_attempt_id
                metadata = (directory/'response_metadata.json').read_text()
                recorded = json.loads(metadata)
                self.assertEqual(recorded['state'], state)
                self.assertFalse((directory/'host_reply_committed.json').exists())
                self.assertEqual(actor.budget.view()['used'], len(requests))
                self.assertEqual(len(requests), 1)
                self.assertNotIn('private gateway body', metadata)
                if state == 'turn_rejected':
                    self.assertEqual(recorded['http_status'], 200)
                    self.assertEqual(recorded['stream_diagnostics'], {
                        'stage': 'host_tool_validation', 'events': 3, 'visible_chars': 0, 'tool_deltas': 0,
                        'terminal_marker': True, 'usage_received': False,
                    })
                else:
                    self.assertEqual(recorded['http_status'], 502)
                    self.assertEqual(recorded['stream_diagnostics'], {'stage': 'http_error_body'})

    def test_chat_stream_replay_requires_the_bound_identity_artifact(self):
        actor, _ = self.client('chat_completions', inline_stream=True,
                               handler=lambda _, reply: chat_stream_reply(reply['model'], 1))
        messages = [{'role': 'system', 'content': 'Fixture rule'}, rgb_message('demo:e000001')]
        actor.complete(messages, TOOLS)
        self.assertEqual(len(list(verified_history_inputs(actor.root, 'chat_completions'))), 1)
        path = actor.root/'chat'/actor.last_attempt_id/'provider_acceptance.json'
        path.write_text('{}')
        self.assertEqual(list(verified_history_inputs(actor.root, 'chat_completions')), [])
        self.assertEqual(actor.summary()['structured_responses_accepted'], 0)

    def test_explicit_history_preserves_timeout_none_in_both_chat_modes(self):
        for streamed in (False, True):
            with self.subTest(streamed=streamed):
                handler = None
                if streamed:
                    handler = lambda _, reply: chat_stream_reply(reply['model'], 1)
                actor, requests = self.client('chat_completions', name=str(streamed), timeout=None,
                                               inline_stream=streamed, handler=handler)
                messages = [{'role': 'system', 'content': 'Fixture rule'}, rgb_message('demo:e000001')]
                actor.complete(messages, TOOLS)
                self.assertEqual(len(requests), 1)
                self.assertEqual(actor.summary()['structured_responses_accepted'], 1)

    def test_inline_stream_is_opt_in_for_chat_and_unsupported_for_messages(self):
        settings = draft('chat_completions')
        settings['primary'] = {**settings['primary'], 'api': {**settings['primary']['api'], 'inline_stream': True}}
        protocol = configure_models(settings)
        self.assertTrue(protocol['primary']['api']['inline_stream'])
        self.assertNotIn('inline_stream', protocol['manager']['api'])
        self.assertTrue(model_settings(protocol)['primary'].inline_stream)
        settings['primary']['api']['inline_stream'] = 'true'
        with self.assertRaises(ValueError):
            model_settings(settings)
        unsupported = draft('anthropic_messages')
        unsupported['primary'] = {**unsupported['primary'], 'api': {'inline_stream': True}}
        with self.assertRaises(ValueError):
            model_settings(unsupported)

    def test_images_original_reply_and_receipt_replay_with_action_provenance(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                actor, requests = self.client(backend)
                observation = 'demo:e000001'
                messages = [{'role': 'system', 'content': 'Fixture rule'}, rgb_message(observation)]
                first = actor.complete(messages, TOOLS)
                attempt = append_receipt(messages, first)
                actor.complete(messages, TOOLS)
                first_wire, second_wire = [json.loads(req.content) for req in requests]
                offset = 1 if backend == 'chat_completions' else 0
                self.assertEqual(first_wire['messages'][offset], second_wire['messages'][offset])
                assistant = second_wire['messages'][offset + 1]
                if backend == 'anthropic_messages':
                    self.assertEqual(assistant['content'], [{'type': 'text', 'text': VISIBLE}])
                    self.assertEqual(requests[0].headers['anthropic-version'], '2026-10-21')
                else:
                    self.assertEqual(assistant['content'], VISIBLE)
                    self.assertIs(first_wire['response_format']['json_schema']['strict'], True)
                read = second_wire['messages'][-1]['content']
                self.assertEqual(len(read), 1)
                history = json.loads(read[0]['text'])['conversation']
                self.assertEqual(history, [{'role': 'tool', 'tool_call_id': attempt,
                                            'content': 'Public fixture result'}])
                image = first_wire['messages'][offset]['content'][1]
                encoded = image['source']['data'] if backend == 'anthropic_messages' else image['image_url']['url'].split(',')[1]
                self.assertEqual(base64.b64decode(encoded), JPEG)
                proven = list(verified_history_inputs(actor.root, backend))
                self.assertEqual(len(proven), 2)
                for received, raw in zip(proven, requests):
                    self.assertEqual(received[1]['wire_sha256'], hashlib.sha256(raw.content).hexdigest())
                    self.assertEqual(received[1]['body_bytes'], len(raw.content))
                window = accepted_actor_context(actor.root, actor.last_attempt_id)
                self.assertEqual([turn.attempt for turn in window], [attempt, actor.last_attempt_id])
                self.assertEqual([turn.session for turn in window], [actor.session_id]*2)
                self.assertEqual(window[-1].tool, 'finish_task')
                self.assertEqual(window[-1].arguments, {'color': 'blue'})
                self.assertEqual(window[-1].conversation[0]['tool_call_id'], attempt)
                retained = list(accepted_actor_inputs(actor.root, through_wall_time=float('inf')))
                self.assertEqual([turn['views'][0]['delivered_in_attempt'] for turn in retained], [attempt]*2)
                judgment = _finish_reply(actor.root, actor.last_attempt_id, observation)
                self.assertEqual(judgment[0], {'color': 'blue'})
                self.assertEqual(reported_total(actor.summary()), 64)
                _, sessions = archived_attempts(actor.root, backend)
                self.assertEqual(sessions[actor.session_id]['input_tokens'], 40)
                self.assertEqual(sessions[actor.session_id]['cached_input_tokens'], 6)
                self.assertEqual(sessions[actor.session_id]['reasoning_output_tokens'], 10)
                for path in actor.root.rglob('*.json'):
                    self.assertNotIn('private trace', path.read_text())

    def test_actor_read_authority_rejects_an_altered_retained_input(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                actor, _ = self.client(backend)
                messages = [{'role': 'user', 'content': 'Fixture request'}]
                first = append_receipt(messages, actor.complete(messages, TOOLS))
                actor.complete(messages, TOOLS)
                self.assertEqual(len(accepted_actor_context(actor.root, actor.last_attempt_id)), 2)
                folder, = [path.parent for path in actor.root.glob(f'*/{first}/invocation.json')]
                receipt_input = folder/'input/prompt.txt'
                receipt_input.write_bytes(receipt_input.read_bytes() + b' ')
                self.assertEqual(accepted_actor_context(actor.root, actor.last_attempt_id), ())

    def test_historical_interval_images_require_both_receipt_and_endpoint_identity(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                actor, requests = self.client(backend)
                messages = [{'role': 'user', 'content': 'Fixture request'}]
                first = actor.complete(messages, TOOLS)
                identity = {
                    'source_episode': 'archive_A', 'witness_id': 'archive_A:e000002',
                    'observation_id': 'archive_A:e000001', 'witness_end': 'before',
                    'camera': 'head', 'sha256': hashlib.sha256(JPEG).hexdigest(),
                }
                def historical_tool_reply(ref):
                    return [{'type': 'text', 'text': 'Fixture interval'},
                            *rgb_parts([(ref, JPEG)], temporal_role='historical_observed_interval')]

                append_receipt(messages, first, historical_tool_reply({**identity, 'witness_id': 'archive_B:e000002'}))
                with self.assertRaises(HistoryTransportFailure):
                    actor.complete(messages, TOOLS)
                self.assertEqual(len(requests), 1)
                self.assertEqual(actor.budget.view()['used'], 1)
                messages[-1]['content'] = historical_tool_reply(identity)
                actor.complete(messages, TOOLS)
                self.assertEqual(len(requests), 2)
                window = accepted_actor_context(actor.root, actor.last_attempt_id)
                delivered = window[-1].conversation[0]['content'][1]['text']
                self.assertEqual(json.loads(delivered.removeprefix('RGB_REFERENCE '))['witness_id'],
                                 identity['witness_id'])

    def test_exact_chat_alias_commits_native_history_and_preserves_provider_spelling(self):
        alternate = 'upstream/actor-fixture'
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                def reply(_request, native):
                    model = alternate if len(requests) == 1 else native['model']
                    if streaming:
                        return chat_stream_reply(model, len(requests))
                    return httpx.Response(200, json={**native, 'model': model})

                actor, requests = self.client('chat_completions', name=str(streaming), handler=reply,
                                              inline_stream=streaming, reported_model_aliases=(alternate,))
                messages = [{'role': 'user', 'content': 'Fixture'}]
                first = append_receipt(messages, actor.complete(messages, TOOLS))
                actor.complete(messages, TOOLS)
                rows = list(verified_history_inputs(actor.root, 'chat_completions'))
                self.assertEqual([row[1]['reported_model'] for row in rows], [alternate, 'gateway/actor-fixture'])
                window = accepted_actor_context(actor.root, actor.last_attempt_id)
                self.assertEqual([turn.attempt for turn in window], [first, actor.last_attempt_id])
                self.assertEqual(actor.budget.view()['used'], 2)
                self.assertEqual(reported_total(actor.summary()), 64)

    def test_configured_chat_names_must_be_exact_and_constant_within_response(self):
        raw = draft('chat_completions')
        raw['primary']['api']['reported_model_aliases'] = ['upstream/actor-fixture']
        self.assertEqual(configure_models(raw)['primary']['api']['reported_model_aliases'], ['upstream/actor-fixture'])
        for aliases in ('upstream/actor-fixture', [''], ['top model'], ['gateway/actor-fixture'], ['a', 'a']):
            with self.subTest(aliases=aliases), self.assertRaises(ValueError):
                model_settings({**raw, 'primary': {**raw['primary'],
                               'api': {**raw['primary']['api'], 'reported_model_aliases': aliases}}})

        def changed(_request, native):
            def switch_model(frames):
                return [frames[0], {**frames[1], 'model': native['model']}, *frames[2:]]

            return chat_stream_reply('upstream/actor-fixture', 1, transform=switch_model)

        actor, _ = self.client('chat_completions', handler=changed, inline_stream=True,
                               reported_model_aliases=('upstream/actor-fixture',))
        with self.assertRaises(HistoryTransportFailure):
            actor.complete([{'role':'user','content':'Fixture'}], TOOLS)
        self.assertEqual(actor.budget.view()['used'], 1)
        self.assertFalse(list(verified_history_inputs(actor.root, 'chat_completions')))

    def test_manager_transactions_keep_role_allowance_without_history_crossover(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                manager, requests = self.client(backend, role='manager')
                manager.complete([{'role': 'user', 'content': 'first private fixture string'}], TOOLS)
                original = manager.session_id
                manager.start_transaction()
                manager.complete([{'role': 'user', 'content': 'second fixture string'}], TOOLS)
                self.assertNotIn(b'first private fixture string', requests[1].content)
                groups = [entry[1]['session_id'] for entry in verified_history_inputs(
                    manager.root, backend, role='manager')]
                self.assertEqual(groups, [original, manager.session_id])
                self.assertNotEqual(*groups)
                self.assertEqual(manager.budget.view()['used'], 2)

    def test_bounded_chat_keeps_text_and_records_exact_image_loss_on_replay(self):
        actor, requests = self.client('chat_completions', max_request_bytes=32_000,
                                      prune_old_images_to_fit=True)
        observation = 'demo:e000001'
        jpeg = b'\xff\xd8' + b'\xa0' * 20_000 + b'\xff\xd9'
        messages = [rgb_message(observation, jpeg)]
        first_attempt = append_receipt(messages, actor.complete(messages, TOOLS))
        append_receipt(messages, actor.complete(messages, TOOLS), '公开回执' * 800)
        reply = actor.complete(messages, TOOLS)

        before, retained, pruned = [json.loads(req.content)['messages'] for req in requests]
        self.assertEqual(before[1], retained[1])
        self.assertEqual(pruned[1]['content'], [before[1]['content'][0],
                                              {'type': 'text', 'text': OMITTED_IMAGE_TEXT}])
        self.assertEqual(retained[2:], pruned[2:4])
        self.assertIn('公开回执', pruned[-1]['content'][0]['text'])
        self.assertTrue(all(len(req.content) <= 32_000 for req in requests))
        self.assertEqual(actor.last_delivery['image_history_cutoff'], 1)
        submitted = list(verified_history_inputs(actor.root, 'chat_completions'))
        self.assertEqual([turn[1]['image_history_cutoff'] for turn in submitted], [0, 0, 1])
        self.assertEqual([turn[1]['wire_sha256'] for turn in submitted],
                         [hashlib.sha256(req.content).hexdigest() for req in requests])
        visible = list(accepted_actor_inputs(actor.root, through_wall_time=float('inf')))
        self.assertEqual([turn['observation'] for turn in visible], [observation] * 3)
        self.assertEqual([turn['views'][0]['delivered_in_attempt'] for turn in visible[:2]],
                         [first_attempt] * 2)
        self.assertEqual(visible[2]['views'], ())
        judgment = _finish_reply(actor.root, actor.last_attempt_id, observation)
        self.assertEqual(judgment, ({'color': 'blue'}, submitted[2][3]))

        # A single new packet that will not fit is rejected before dispatch.
        append_receipt(messages, reply)
        messages.append(rgb_message('demo:e000002', jpeg + b'\xa0' * 20_000))
        with self.assertRaisesRegex(HistoryTransportFailure, 'body limit'):
            actor.complete(messages, TOOLS)
        self.assertEqual(len(requests), 3)
        self.assertEqual(actor.budget.view()['used'], 3)

    def test_bounded_chat_removes_only_old_image_packets_for_the_count_limit(self):
        actor, requests = self.client('chat_completions', max_request_bytes=20_000,
                                      max_request_images=1, prune_old_images_to_fit=True)
        messages = [rgb_message('demo:e000001')]
        append_receipt(messages, actor.complete(messages, TOOLS))
        jpeg = b'\xff\xd8different\xff\xd9'
        messages.append(rgb_message('demo:e000002', jpeg))
        append_receipt(messages, actor.complete(messages, TOOLS))
        actor.complete(messages, TOOLS)
        for request in requests[1:]:
            contents = json.loads(request.content)['messages']
            attachments = [part['image_url']['url'].split(',')[1]
                           for message in contents if message['role'] == 'user'
                           for part in message['content'] if part['type'] == 'image_url']
            self.assertEqual([base64.b64decode(image) for image in attachments], [jpeg])
        self.assertEqual(len(list(verified_history_inputs(actor.root, 'chat_completions'))), 3)

    def test_bounded_chat_option_requires_an_explicit_byte_limit(self):
        protocol = draft('chat_completions')
        primary = protocol['primary']
        protocol['primary'] = {**primary, 'api': {**primary['api'], 'prune_old_images_to_fit': True}}
        with self.assertRaisesRegex(ValueError, 'request byte limit'):
            configure_models(protocol)
        protocol['primary']['api']['max_request_bytes'] = 900_000
        frozen = configure_models(protocol)
        self.assertEqual(configure_models(frozen), frozen)
        self.assertTrue(model_settings(frozen)['primary'].prune_old_images_to_fit)
        self.assertFalse(model_settings(frozen)['manager'].prune_old_images_to_fit)

    def test_chat_compaction_fits_a_native_request_and_replays_its_exact_bytes(self):
        def answer(request, reply):
            return httpx.Response(200, json=native_function_reply(reply))

        settings = {'max_request_bytes': 19_000, 'prune_old_images_to_fit': True,
                    'native_tool_calls': True}
        actor, requests = self.client('chat_completions', handler=answer,
                                      compact_host_json_to_fit=True, **settings)
        control, normal = self.client('chat_completions', 'control', handler=answer, **settings)
        old_jpeg = b'\xff\xd8' + b'\x92' * 9_000 + b'\xff\xd9'
        new_jpeg = b'\xff\xd8new\xff\xd9'
        messages = [rgb_message('demo:e000001', old_jpeg)]
        control_messages = [rgb_message('demo:e000001', old_jpeg)]
        tool_result = {'samples': list(range(3_000)), 'note': 'two  spaces "quoted" 人'}
        original_tool_result = json.dumps(tool_result, ensure_ascii=False)
        append_receipt(messages, actor.complete(messages, TOOLS), original_tool_result)
        append_receipt(control_messages, control.complete(control_messages, TOOLS), original_tool_result)
        self.assertEqual(requests[0].content, normal[0].content)
        self.assertNotIn('host_json_compaction', actor.last_delivery)
        messages.append(rgb_message('demo:e000002', new_jpeg))
        control_messages.append(rgb_message('demo:e000002', new_jpeg))
        with self.assertRaisesRegex(HistoryTransportFailure, 'body limit'):
            control.complete(control_messages, TOOLS)
        self.assertEqual(control.budget.view()['used'], 1)

        reply = actor.complete(messages, TOOLS)
        attempt = actor.last_attempt_id
        invocation_path = actor.root / 'chat' / attempt / 'invocation.json'
        invocation = json.loads(invocation_path.read_bytes())
        comparison = json.loads((control.root/'chat'/control.last_attempt_id/'invocation.json').read_bytes())
        self.assertEqual(invocation['host_json_compaction']['uncompacted_wire_sha256'], comparison['request_sha256'])
        self.assertEqual(invocation['host_json_compaction']['uncompacted_bytes'], comparison['body_bytes'])
        self.assertEqual(actor.last_delivery['host_json_compaction'], invocation['host_json_compaction'])
        wire = json.loads(requests[1].content)
        result, = [msg for msg in wire['messages'] if msg['role'] == 'tool']
        self.assertEqual(result['tool_call_id'], 'call_1')
        self.assertEqual(result['content'], encode_request(tool_result).decode())
        original_image = json.loads(requests[0].content)['messages'][1]['content'][1]
        self.assertNotIn(original_image['image_url']['url'], requests[1].content.decode())
        self.assertIn(base64.b64encode(new_jpeg), requests[1].content)
        self.assertEqual(invocation['image_history_cutoff'], comparison['image_history_cutoff'])
        self.assertLessEqual(len(requests[1].content), settings['max_request_bytes'])

        append_receipt(messages, reply, 'Public text  with spacing')
        third = actor.complete(messages, TOOLS)
        replay = list(verified_history_inputs(actor.root, 'chat_completions'))
        self.assertEqual([entry[1]['wire_sha256'] for entry in replay],
                         [hashlib.sha256(request.content).hexdigest() for request in requests])
        self.assertIn(b'Public text  with spacing', requests[2].content)
        append_receipt(messages, third)
        messages.append(rgb_message('demo:e000003', old_jpeg * 3))
        with self.assertRaisesRegex(HistoryTransportFailure, 'body limit'):
            actor.complete(messages, TOOLS)
        self.assertEqual(len(requests), 3)
        self.assertEqual(actor.budget.view()['used'], 3)
        invocation['host_json_compaction']['changed_fields'] += 1
        invocation_path.write_text(json.dumps(invocation))
        self.assertEqual(len(list(verified_history_inputs(actor.root, 'chat_completions'))), 1)

    def test_chat_compaction_preserves_other_wire_fields_and_invalid_json(self):
        text = '{ "conversation": [], "quoted": "two  spaces" }'
        invalid = '{ "n": 1, "n": 2 }'
        messages = [
            {'role': 'system', 'content': text},
            {'role': 'user', 'content': [{'type': 'text', 'text': text}]},
            {'role': 'assistant', 'content': text},
            {'role': 'tool', 'content': invalid},
            {'role': 'tool', 'content': r'{ "n": -0.00e+03, "s": "a  b \"c\" \u4eba" }'},
        ]
        wire, changed = compact_host_json(encode_request({'messages': messages}))
        self.assertEqual(changed, 2)
        messages[1]['content'][0]['text'] = '{"conversation":[],"quoted":"two  spaces"}'
        messages[-1]['content'] = r'{"n":-0.00e+03,"s":"a  b \"c\" \u4eba"}'
        self.assertEqual(json.loads(wire), {'messages': messages})

    def test_chat_compaction_option_requires_a_boolean_and_explicit_byte_limit(self):
        protocol = draft('chat_completions')
        primary = protocol['primary']
        api = {**primary['api'], 'compact_host_json_to_fit': True}
        protocol['primary'] = {**primary, 'api': api}
        with self.assertRaisesRegex(ValueError, 'request byte limit'):
            configure_models(protocol)
        api['max_request_bytes'] = 1_000_000
        frozen = configure_models(protocol)
        self.assertEqual(configure_models(frozen), frozen)
        self.assertTrue(model_settings(frozen)['primary'].compact_host_json_to_fit)
        self.assertFalse(model_settings(frozen)['manager'].compact_host_json_to_fit)
        api['compact_host_json_to_fit'] = 'true'
        with self.assertRaisesRegex(ValueError, 'requires a boolean'):
            configure_models(protocol)

    def test_smaller_evidence_page_setting_is_pinned_to_the_chat_manager(self):
        protocol = draft('chat_completions')
        manager = protocol['manager']
        protocol['manager'] = {**manager, 'api':{**manager['api'], 'evidence_max_images':4}}
        resolved = configure_models(protocol)
        self.assertEqual(resolved, configure_models(resolved))
        settings = model_settings(resolved)
        self.assertEqual(settings['primary'].evidence_max_images, 6)
        self.assertEqual(settings['manager'].evidence_max_images, 4)
        client, requests = self.client('chat_completions', role='manager', evidence_max_images=4)
        metadata = json.loads((client.root/'chat_role_contract.json').read_bytes())
        self.assertEqual(metadata['evidence_max_images'], 4)
        self.assertEqual(client.evidence_max_images, 4)
        self.assertEqual(requests, [])
        protocol['primary'] = protocol['manager']
        with self.assertRaisesRegex(ValueError, 'unsupported option'):
            configure_models(protocol)

    def test_timeout_and_bad_terminal_envelope_are_debited_once_without_retry(self):
        def disconnected(*_):
            raise httpx.ReadTimeout('Public fixture lost its reply')

        def wrong_model(_, payload):
            return httpx.Response(200, json={**payload, 'model': 'another-model'})

        def incomplete(_, payload):
            if 'choices' in payload:
                payload['choices'][0]['finish_reason'] = 'length'
            else:
                payload['stop_reason'] = 'max_tokens'
            return httpx.Response(200, json=payload)

        for backend in BACKENDS:
            for handler in (disconnected, wrong_model, incomplete):
                with self.subTest(backend=backend, error=handler.__name__):
                    actor, requests = self.client(backend, handler.__name__, handler=handler)
                    messages = [{'role': 'user', 'content': 'One decision'}]
                    for _ in range(2):
                        with self.assertRaises(HistoryTransportFailure):
                            actor.complete(messages, TOOLS)
                    self.assertEqual(len(requests), 1)
                    self.assertEqual(actor.budget.view()['used'], 1)
                    self.assertEqual(actor.summary()['outcome_unknown'], 1)
                    self.assertIsNone(actor.last_delivery)
                    self.assertEqual(list(verified_history_inputs(actor.root, backend)), [])
                    expected_tokens = None if handler is disconnected else 32
                    self.assertEqual(observed_total(actor.summary()), expected_tokens)

    def test_capacity_and_mixed_error_are_distinct(self):
        for backend in BACKENDS:
            for mixed in (False, True):
                with self.subTest(backend=backend, mixed=mixed):
                    def denied(_, payload):
                        error = {'type': 'error', 'error': {'type': 'rate_limit_error'}}
                        if mixed:
                            error['id'] = payload['id']
                        return httpx.Response(429, json=error)

                    actor, requests = self.client(backend, f'capacity_{mixed}', handler=denied)
                    with self.assertRaises(HistoryTransportFailure):
                        actor.complete([{'role': 'user', 'content': 'One decision'}], TOOLS)
                    self.assertEqual(len(requests), 1)
                    self.assertEqual(actor.summary()['native_failed_turns'], int(not mixed))
                    self.assertEqual(actor.summary()['outcome_unknown'], int(mixed))

    def test_preflight_rejects_wrong_receipts_and_excess_images_before_reserving(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                actor, requests = self.client(backend, max_request_images=1)
                messages = [rgb_message('demo:e000001')]
                first = actor.complete(messages, TOOLS)
                attempt = append_receipt(messages, first)
                messages[-1]['tool_call_id'] = 'different_attempt'
                with self.assertRaisesRegex(HistoryTransportFailure, 'last accepted tool'):
                    actor.complete(messages, TOOLS)
                messages[-1]['tool_call_id'] = attempt
                messages.append(rgb_message('demo:e000002', b'\xff\xd8extra\xff\xd9'))
                with self.assertRaisesRegex(HistoryTransportFailure, 'image allowance'):
                    actor.complete(messages, TOOLS)
                self.assertEqual(len(requests), 1)
                self.assertEqual(actor.budget.view()['used'], 1)

    def test_changed_public_reply_breaks_entire_suffix(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                actor, _ = self.client(backend)
                messages = [{'role': 'user', 'content': 'Record evidence'}]
                attempt = append_receipt(messages, actor.complete(messages, TOOLS))
                actor.complete(messages, TOOLS)
                _, archive = attempt_archive(actor.root, backend)
                original = archive/attempt/'provider_public_response.json'
                original.write_bytes(original.read_bytes() + b' ')
                self.assertEqual(list(verified_history_inputs(actor.root, backend)), [])

    def test_opt_in_configuration_and_credential_routing(self):
        self.assertEqual(configure_models({})['model_transport'], 'openai_responses')
        self.assertEqual(configure_models({}, 'codex_cli')['manager']['model'], 'gpt-6.1-sol')
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                protocol = configure_models(draft(backend))
                configured = model_settings(protocol)
                self.assertEqual(protocol, configure_models(protocol))
                role = configured['primary']
                self.assertEqual(role.backend, backend)
                allowances = [protocol[name]['calls_per_episode'] for name in ('primary', 'manager')]
                self.assertEqual(allowances, [150, 100])
                self.assertIn(role.credential_env, credential_variables(configured))
                with patch.dict('os.environ', {role.credential_env: 'test-credential'}, clear=True):
                    client = make_client(self.base/backend, role='policy', settings=role,
                                         budget=CallBudget(self.base/backend/'budget.jsonl', 2))
                self.addCleanup(client.close)
                header = 'Authorization' if backend == 'chat_completions' else 'x-api-key'
                expected = 'Bearer test-credential' if backend == 'chat_completions' else 'test-credential'
                self.assertEqual(client.http.headers[header], expected)
                self.assertNotIn(b'test-credential', next(client.root.glob('*_role_contract.json')).read_bytes())

    def test_gateway_must_use_its_own_credential_and_cannot_assume_fast(self):
        for field, value in (('credential_env', 'OPENAI_API_KEY'), ('base_url', 'http://chat.example/v1'),
                             ('reported_model', '')):
            protocol = draft('chat_completions')
            protocol['primary']['api'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                configure_models(protocol)
        protocol = draft('anthropic_messages')
        protocol['manager']['service_tier'] = 'fast'
        with self.assertRaises(ValueError):
            configure_models(protocol)


if __name__ == '__main__':
    unittest.main()
