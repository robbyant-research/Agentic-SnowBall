"""Exercise the public request contract and fail-closed API accounting offline."""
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
from snowball.native_usage import reported_total
from snowball.transport.openai_responses import OpenAIResponsesClient, ResponsesFailure
from snowball.transport.providers import model_settings


SETTINGS = model_settings({'model_transport': 'openai_responses', 'primary': {}, 'manager': {}})
TOOLS = [{'type': 'function', 'function': {
    'name': 'report', 'description': 'Record a visible finding',
    'parameters': {'type': 'object', 'properties': {'color': {'type': 'string'}}},
}}]
USAGE = {'input_tokens': 28, 'output_tokens': 9, 'total_tokens': 37,
         'input_tokens_details': {'cached_tokens': 7},
         'output_tokens_details': {'reasoning_tokens': 3}}


class ResponsesTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.requests = []

    def client(self, handler=None, role='policy', *, background=False, settings=None):
        http = httpx.Client(transport=httpx.MockTransport(handler or self.answer))
        self.addCleanup(http.close)
        budget = CallBudget(self.root / 'allowance.jsonl', 4)
        if settings is None:
            settings = replace(SETTINGS['primary' if role == 'policy' else role], background=background)
        return OpenAIResponsesClient(
            self.root, role=role, settings=settings, budget=budget, http=http,
        )

    def answer(self, request):
        payload = json.loads(request.content)
        self.requests.append((request, payload))
        return httpx.Response(200, headers={'x-request-id': 'sample'}, json={
            'id': f'resp_test{len(self.requests)}', 'status': 'completed',
            'previous_response_id': payload.get('previous_response_id'),
            'model': payload['model'], 'service_tier': 'fast' if payload['service_tier']=='priority' else 'default',
            'usage': USAGE, 'output': [{'type': 'reasoning', 'summary': [{'text': 'opaque'}]},
                {'type': 'message', 'role': 'assistant', 'status': 'completed', 'content': [
                    {'type': 'output_text', 'text': '{"tool":"report","arguments_json":"{\\"color\\":\\"blue\\"}"}'},
                ]}],
        })

    def test_policy_sends_exact_jpeg_and_then_appends_only_new_host_material(self):
        from snowball.transport.openai_responses import verified_request_archive

        actor = self.client()
        image = b'\xff\xd8\xff\xd9'
        uri = 'data:image/jpeg;base64,' + base64.b64encode(image).decode()
        digest = hashlib.sha256(image).hexdigest()
        ref = {'observation_id': 'episode:e000001', 'camera': 'cam_head',
               'temporal_role': 'new_observation', 'sha256': digest}
        wrist_ref = {**ref, 'camera': 'cam_right_wrist'}
        messages = [{'role': 'system', 'content': 'Synthetic read-only policy'},
                    {'role': 'user', 'content': [
                        {'type': 'text', 'text': 'RGB_REFERENCE ' + json.dumps(ref)},
                        {'type': 'image_url', 'image_url': {'url': uri}},
                        {'type': 'text', 'text': 'RGB_REFERENCE ' + json.dumps(wrist_ref)},
                        {'type': 'image_url', 'image_url': {'url': uri}},
                    ]}]
        first = actor.complete(messages, TOOLS)['choices'][0]['message']
        self.assertEqual([(view['camera'],view['attachment']) for view in actor.last_delivery['views']],
                         [('cam_head',1),('cam_right_wrist',1)])
        call = first['tool_calls'][0]['id']
        messages.extend([first, {'role': 'tool', 'tool_call_id': call, 'content': 'Read-only receipt'}])
        actor.complete(messages, TOOLS)
        expected_first, expected_second = [item[1] for item in self.requests]
        self.assertEqual(expected_first['input'][0]['content'][1]['image_url'], uri)
        self.assertEqual(len(expected_first['input'][0]['content']), 2)
        self.assertEqual(expected_first['text']['format']['schema']['properties']['tool']['enum'], ['report'])
        self.assertNotIn('previous_response_id', expected_first)
        self.assertEqual(expected_second['previous_response_id'], 'resp_test1')
        self.assertEqual(len(expected_second['input'][0]['content']), 1)
        self.assertIn('Read-only receipt', expected_second['input'][0]['content'][0]['text'])
        accepted = actor.last_attempt_id
        folder = self.root/'api'/accepted
        delivery = json.loads((folder/'delivery.json').read_text())
        self.assertEqual(delivery['wire_sha256'], hashlib.sha256(self.requests[1][0].content).hexdigest())
        provider = json.loads((folder/'provider_public_response.json').read_text())
        self.assertEqual(provider['output'][1]['content'][0]['text'],
                         '{"tool":"report","arguments_json":"{\\"color\\":\\"blue\\"}"}')
        self.assertTrue((folder/'host_reply_committed.json').is_file())
        for attempt in (call, accepted):
            self.assertTrue(verified_request_archive(self.root, attempt))
        self.assertEqual((actor.summary()['model_attempts'], reported_total(actor.summary())), (2, 74))
        for path in self.root.rglob('*.json'):
            self.assertNotIn('"opaque"', path.read_text())

    def test_new_manager_transaction_starts_a_clean_provider_chain(self):
        client = self.client(role='manager')
        client.complete([{'role': 'user', 'content': 'review one'}], TOOLS)
        first_session = client.session_id
        client.start_transaction()
        client.complete([{'role': 'user', 'content': 'review two'}], TOOLS)
        self.assertNotEqual(first_session, client.session_id)
        self.assertTrue(all(item[1]['service_tier'] == 'priority' for item in self.requests))
        self.assertTrue(all('previous_response_id' not in item[1] for item in self.requests))
        self.assertEqual(client.budget.view()['used'], 2)

    def test_unknown_result_charges_once_and_never_implicitly_tries_again(self):
        calls = []

        def no_response(request):
            calls.append(request)
            raise httpx.ReadTimeout('Response unknown')

        client = self.client(no_response)
        messages = [{'role': 'user', 'content': 'One read'}]
        for _ in range(2):
            with self.assertRaises(ResponsesFailure):
                client.complete(messages, TOOLS)
        self.assertEqual(len(calls), 1)
        self.assertEqual(client.budget.view()['used'], 1)
        self.assertEqual(client.summary()['outcome_unknown'], 1)
        self.assertIsNone(client.last_delivery)

    @staticmethod
    def accepted(response_id):
        event = {'type': 'response.created', 'response': {'id': response_id, 'status': 'queued'}}
        return httpx.Response(200, headers={'x-request-id': 'create'},
                              text=f'event: response.created\ndata: {json.dumps(event)}\n\n')

    def test_background_keeps_the_original_fast_role_parent_and_budget_after_read_loss(self):
        from snowball.transport.openai_responses import verified_host_commit, verified_request_archive

        calls = []
        result = {}

        def provider(request):
            calls.append((request.method, request.url.path))
            if request.method == 'POST':
                result.update(self.answer(request).json())
                return self.accepted(result['id'])
            self.assertEqual(request.url.path, f"/v1/responses/{result['id']}")
            attempt = self.requests[-1][0].headers['x-client-request-id']
            directory = self.root / 'api' / attempt
            self.assertEqual(json.loads((directory / 'response_acceptance.json').read_text())['response_id'],
                             result['id'])
            if len(calls) == 2:
                raise httpx.RemoteProtocolError('Synthetic interrupted GET')
            if len(calls) == 3:
                return httpx.Response(200, json={'id': result['id'], 'status': 'in_progress'})
            return httpx.Response(200, headers={'x-request-id': 'retrieve'}, json=result)

        manager = self.client(provider, role='manager', background=True)
        messages = [{'role': 'user', 'content': 'Read a public record.'}]
        with patch('snowball.transport.response_readback.time.sleep'):
            first = manager.complete(messages, TOOLS)['choices'][0]['message']
            origin = first['tool_calls'][0]['id']
            messages.extend([first, {'role': 'tool', 'tool_call_id': origin, 'content': 'The host read it.'}])
            manager.complete(messages, TOOLS)
        self.assertEqual([item[0] for item in calls], ['POST', 'GET', 'GET', 'GET', 'POST', 'GET'])
        first_native, second_native = [body for _, body in self.requests]
        self.assertIs(first_native['background'], True)
        self.assertIs(first_native['stream'], True)
        self.assertEqual((first_native['service_tier'], second_native['service_tier']), ('priority', 'priority'))
        self.assertEqual(second_native['previous_response_id'], 'resp_test1')
        self.assertEqual(manager.budget.view()['used'], 2)
        self.assertEqual(reported_total(manager.summary()), 74)
        rows = [json.loads(line) for line in (self.root / 'api_calls.jsonl').read_text().splitlines()]
        completed = [row for row in rows if row['state'] == 'turn_complete']
        for row in completed:
            self.assertEqual((row['request_id'], row['readback_request_id']), ('create', 'retrieve'))
            self.assertTrue(verified_request_archive(self.root, row['attempt_id']))
            self.assertTrue(verified_host_commit(self.root, row))
        path = self.root / 'api' / origin / 'response_acceptance.json'
        path.write_text(path.read_text().replace('resp_test1', 'resp_another'))
        self.assertFalse(verified_host_commit(self.root, completed[0]))

    def test_background_stream_without_an_id_preserves_the_unknown_charged_attempt(self):
        methods = []

        def no_identity(request):
            methods.append(request.method)
            return httpx.Response(200, text=': connection closed\n\n')

        actor = self.client(no_identity, background=True)
        messages = [{'role': 'user', 'content': 'One read'}]
        with self.assertRaisesRegex(ResponsesFailure, 'before recording a response ID'):
            actor.complete(messages, TOOLS)
        with self.assertRaisesRegex(ResponsesFailure, 'previous API request was unresolved'):
            actor.complete(messages, TOOLS)
        self.assertEqual(methods, ['POST'])
        self.assertEqual(actor.budget.view()['used'], 1)
        self.assertEqual(actor.summary()['outcome_unknown'], 1)
        self.assertFalse((self.root / 'api' / actor.last_attempt_id / 'response_acceptance.json').exists())

    def test_wrong_readback_identity_never_reaches_the_host(self):
        from snowball.transport.openai_responses import verified_response_acceptance

        def provider(request):
            if request.method == 'POST':
                return self.accepted('resp_original')
            return httpx.Response(200, json={'id': 'resp_other', 'status': 'completed'})

        actor = self.client(provider, background=True)
        with self.assertRaises(ResponsesFailure):
            actor.complete([{'role': 'user', 'content': 'One read'}], TOOLS)
        row = json.loads((self.root / 'api_calls.jsonl').read_text().splitlines()[-1])
        self.assertEqual(row['state'], 'outcome_unknown')
        self.assertEqual(verified_response_acceptance(self.root, row)['response_id'], 'resp_original')
        self.assertIsNone(actor.last_delivery)
        self.assertEqual(actor.budget.view()['used'], 1)
        self.assertFalse((self.root / 'api' / actor.last_attempt_id / 'host_reply_committed.json').exists())

    def test_failed_creation_does_not_start_readback(self):
        methods = []

        def reject(request):
            methods.append(request.method)
            return httpx.Response(429, json={'error': {'code': 'rate_limit_exceeded'}})

        actor = self.client(reject, background=True)
        with self.assertRaisesRegex(ResponsesFailure, 'Responses HTTP 429'):
            actor.complete([{'role': 'user', 'content': 'One read'}], TOOLS)
        self.assertEqual(methods, ['POST'])
        self.assertEqual(actor.budget.view()['used'], 1)
        self.assertEqual(actor.summary()['native_failed_turns'], 1)

    def test_accepted_background_failure_has_auditable_provider_error_and_one_reservation(self):
        from snowball.transport.responses_archive import verified_background_failure

        result = {
            'id': 'resp_failed', 'status': 'failed', 'previous_response_id': None,
            'model': SETTINGS['primary'].model, 'service_tier': SETTINGS['primary'].tier,
            'reasoning': {'effort': SETTINGS['primary'].effort}, 'output': [], 'usage': None,
            'error': {'code': 'credit_balance_exhausted', 'message': 'Provider diagnostic text'},
        }
        requests = []

        def provider(request):
            requests.append((request.method, request.url.path))
            if request.method == 'POST':
                return self.accepted(result['id'])
            return httpx.Response(200, headers={'x-request-id': 'retrieve'}, json=result)

        actor = self.client(provider, background=True)
        messages = [{'role': 'user', 'content': 'One read'}]
        with self.assertRaisesRegex(ResponsesFailure, 'did not complete'):
            actor.complete(messages, TOOLS)
        with self.assertRaisesRegex(ResponsesFailure, 'previous API request was unresolved'):
            actor.complete(messages, TOOLS)
        self.assertEqual(requests, [('POST', '/v1/responses'), ('GET', '/v1/responses/resp_failed')])
        self.assertEqual(actor.budget.view()['used'], 1)
        self.assertIsNone(actor.last_delivery)
        row = json.loads((self.root / 'api_calls.jsonl').read_text().splitlines()[-1])
        self.assertTrue(verified_background_failure(self.root, row))
        self.assertEqual(row['provider_error'], {'code': 'credit_balance_exhausted'})
        self.assertEqual(actor.summary()['native_failed_turns'], 1)
        self.assertEqual(actor.summary()['outcome_unknown'], 0)
        self.assertIsNone(reported_total(actor.summary()))

        public = self.root / 'api' / actor.last_attempt_id / 'provider_public_response.json'
        raw = public.read_text()
        self.assertNotIn('Provider diagnostic text', raw)
        public.write_text(raw.replace('credit_balance_exhausted', 'another_error'))
        self.assertFalse(verified_background_failure(self.root, row))
        self.assertEqual(actor.summary()['native_failed_turns'], 0)
        self.assertEqual(actor.summary()['outcome_unknown'], 1)

    def test_nonfinal_or_inconsistent_replies_do_not_commit(self):
        root = self.root
        for status in ('failed', 'wrong_failure_parent', 'uncoded_failure', 'incomplete', 'cancelled',
                       'marked_completed', 'empty_completed'):
            with self.subTest(status=status):
                self.root = root / status
                result = {}
                poll = 0

                def provider(request):
                    nonlocal poll
                    if request.method == 'POST':
                        result.update(self.answer(request).json())
                        return self.accepted(result['id'])
                    poll += 1
                    if poll == 1:
                        # Even a parseable tool reply cannot act while generation is pending.
                        return httpx.Response(200, json={**result, 'status': 'in_progress'})
                    if status == 'marked_completed':
                        body = {**result, 'incomplete_details': {'reason': 'max_output_tokens'}}
                    elif status == 'empty_completed':
                        body = {**result, 'output': []}
                    elif status == 'failed':
                        body = {**result, 'status': 'failed', 'error': {'code': 'credit_balance_exhausted'}}
                    elif status == 'wrong_failure_parent':
                        body = {**result, 'status': 'failed', 'error': {'code': 'credit_balance_exhausted'},
                                'output': [], 'previous_response_id': 'resp_wrong'}
                    elif status == 'uncoded_failure':
                        body = {**result, 'status': 'failed', 'error': {}, 'output': []}
                    else:
                        body = {**result, 'status': status}
                    return httpx.Response(200, json=body)

                actor = self.client(provider, background=True)
                with patch('snowball.transport.response_readback.time.sleep'), self.assertRaises(ResponsesFailure):
                    actor.complete([{'role': 'user', 'content': 'One read'}], TOOLS)
                self.assertIsNone(actor.last_delivery)
                self.assertEqual(poll, 2)
                self.assertEqual(actor.budget.view()['used'], 1)
                self.assertEqual(actor.summary()['native_failed_turns'], 0)
                folder = self.root / 'api' / actor.last_attempt_id
                self.assertTrue((folder / 'response_acceptance.json').is_file())
                self.assertFalse((folder / 'host_reply_committed.json').exists())

    def test_presets_preserve_the_per_role_background_option(self):
        from snowball.transport.configure import configure_models

        protocol = configure_models({'manager': {'api': {'background': True}}})
        models = model_settings(protocol)
        self.assertTrue(models['manager'].background)
        self.assertEqual(models['manager'].tier, 'priority')
        self.assertFalse(models['primary'].background)
        with self.assertRaisesRegex(ValueError, 'must be a JSON boolean'):
            configure_models({'primary': {'api': {'background': 'true'}}})

    def test_completed_reply_with_unexpected_item_has_usage_and_no_action(self):
        def invalid_reply(request):
            raw = self.answer(request).json()
            raw['output'].append({'type': 'web_search_call'})
            return httpx.Response(200, json=raw)

        actor = self.client(invalid_reply)
        with self.assertRaises(ResponsesFailure):
            actor.complete([{'role': 'user', 'content': 'One read'}], TOOLS)
        self.assertEqual(actor.summary()['structured_responses_accepted'], 0)
        self.assertEqual(actor.summary()['completed_turns'], 1)
        self.assertEqual(reported_total(actor.summary()), 37)
        self.assertIsNone(actor.last_delivery)

    def test_custom_https_endpoint_requires_a_separate_credential(self):
        custom = {'model_transport': 'openai_responses',
                  'primary': {'api': {'base_url': 'https://provider.example/v1'}}, 'manager': {}}
        with self.assertRaises(ValueError):
            model_settings(custom)
        custom['primary']['api']['credential_env'] = 'OTHER_PROVIDER_KEY'
        selected = model_settings(custom)['primary']
        self.assertIsNone(selected.compact_threshold)
        self.assertEqual(selected.credential_env, 'OTHER_PROVIDER_KEY')

    def test_nonreasoning_model_preserves_request_and_receipt_audit(self):
        from snowball.transport.configure import configure_models
        from snowball.transport.openai_responses import verified_request_archive

        protocol = configure_models({'primary': {'model': 'vision-2025-04-14', 'effort': None}})
        models = model_settings(protocol)
        actor = self.client(settings=models['primary'])
        actor.complete([{'role': 'user', 'content': 'Inspect the supplied observation'}], TOOLS)
        payload = self.requests[0][1]
        self.assertNotIn('reasoning', payload)
        self.assertNotIn('context_management', payload)
        self.assertEqual(payload['model'], 'vision-2025-04-14')
        self.assertEqual(models['manager'], SETTINGS['manager'])
        self.assertTrue(verified_request_archive(self.root, actor.last_attempt_id))
        self.assertEqual(actor.summary()['structured_responses_accepted'], 1)

    def test_null_effort_is_scoped_to_current_responses_transport(self):
        from snowball.transport.configure import configure_models

        with self.assertRaisesRegex(ValueError, 'required for Codex CLI'):
            configure_models({'primary': {'effort': None}}, transport='codex_cli')
        with self.assertRaisesRegex(ValueError, 'required for the legacy background transport'):
            model_settings({
                'model_transport': 'openai_responses',
                'responses_background_timeout_seconds': 600,
                'primary': {'model': 'vision-2025-04-14', 'effort': None, 'service_tier': 'default'},
                'manager': {},
            })

    def test_receipt_id_mismatch_is_rejected_before_spending_a_call(self):
        actor = self.client()
        messages = [{'role': 'user', 'content': 'First read'}]
        reply = actor.complete(messages, TOOLS)['choices'][0]['message']
        messages.extend([reply, {'role':'tool', 'tool_call_id':'another-attempt', 'content':'Wrong receipt'}])
        with self.assertRaises(ResponsesFailure):
            actor.complete(messages, TOOLS)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(actor.budget.view()['used'], 1)

    def test_in_place_prefix_insertion_cannot_resubmit_old_input(self):
        actor = self.client()
        messages = [{'role': 'user', 'content': 'Start'}]
        reply = actor.complete(messages, TOOLS)['choices'][0]['message']
        messages.insert(0, {'role': 'user', 'content': 'Inserted later'})
        messages.extend([reply, {'role': 'tool', 'tool_call_id': reply['tool_calls'][0]['id'], 'content': 'Receipt'}])
        with self.assertRaisesRegex(ResponsesFailure, 'prefix changed'):
            actor.complete(messages, TOOLS)
        self.assertEqual(actor.budget.view()['used'], 1)
        self.assertEqual(len(self.requests), 1)

    def test_durable_commit_failure_blocks_resubmission(self):
        from snowball.transport import openai_responses

        actor = self.client()
        messages = [{'role':'user', 'content':'First read'}]
        reply = actor.complete(messages, TOOLS)['choices'][0]['message']
        messages.extend([reply, {'role':'tool', 'tool_call_id':reply['tool_calls'][0]['id'], 'content':'Next'}])
        write = openai_responses.write_once

        def failed_marker(path, value):
            if path.name == 'host_reply_committed.json':
                raise OSError('Synthetic local write failure')
            return write(path,value)

        with patch.object(openai_responses, 'write_once', side_effect=failed_marker):
            with self.assertRaises(OSError):
                actor.complete(messages, TOOLS)
        with self.assertRaises(ResponsesFailure):
            actor.complete(messages, TOOLS)
        self.assertEqual(actor.budget.view()['used'], 2)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(actor.summary()['structured_responses_accepted'], 1)
        self.assertEqual(actor.summary()['outcome_unknown'], 1)
        ledger = [json.loads(line) for line in (self.root/'api_calls.jsonl').read_text().splitlines()]
        self.assertEqual(ledger[-1]['state'], 'provider_complete')
        with self.assertRaisesRegex(ResponsesFailure, 'existing API role'):
            self.client()
        self.assertEqual(len(self.requests), 2)

    def test_new_navigation_does_not_claim_old_question_as_retained(self):
        actor = self.client()
        navigation = {'id': 'dq1'}
        actor.knowledge_provider = lambda: {'decision_question': navigation}
        messages = [{'role': 'user', 'content': 'Start'}]
        reply = actor.complete(messages, TOOLS)['choices'][0]['message']
        messages.extend([reply, {'role': 'tool', 'tool_call_id': reply['tool_calls'][0]['id'],
                                 'content': json.dumps({'decision_question': {'id': 'dq1'}})}])
        reply = actor.complete(messages, TOOLS)['choices'][0]['message']
        navigation['id'] = 'dq2'
        messages.extend([reply, {'role': 'tool', 'tool_call_id': reply['tool_calls'][0]['id'], 'content': 'Receipt'}])
        actor.complete(messages, TOOLS)
        self.assertEqual(actor.last_delivery['decision_question_id'], 'dq1')
        self.assertEqual(actor.last_delivery['decision_question_navigation'], 'dq2')
        self.assertEqual(actor.last_delivery['decision_question_state'], 'stale')
        self.assertFalse(actor.last_delivery['decision_question_retained'])

    def test_compacted_question_cannot_claim_later_unchanged_delivery(self):
        def compaction(request):
            data = self.answer(request).json()
            if len(self.requests) == 3:
                data['output'].insert(0, {'type':'compaction','encrypted_content':'private-opaque'})
            return httpx.Response(200,json=data)

        actor = self.client(compaction)
        actor.knowledge_provider = lambda: {'decision_question':{'id':'dq1'}}
        messages = [{'role':'user','content':'Start'}]
        states = []
        for i in range(4):
            reply = actor.complete(messages, TOOLS)['choices'][0]['message']
            states.append(actor.last_delivery.get('decision_question_state'))
            receipt = json.dumps({'decision_question': {'id':'dq1'}}) if i==0 else 'Host receipt'
            messages.extend([reply, {'role':'tool','tool_call_id':reply['tool_calls'][0]['id'],'content':receipt}])
        self.assertEqual(states, ['navigation_only','new','lost','lost'])
        self.assertEqual(actor.last_delivery['views'], [])
        self.assertFalse(actor.last_delivery['decision_question_retained'])
        folder = self.root/'api'/actor.last_attempt_id
        self.assertNotIn('private-opaque', (folder/'provider_public_response.json').read_text())
