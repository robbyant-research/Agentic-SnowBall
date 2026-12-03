"""Transport regressions with a mocked official response, no paid requests."""
import base64
import hashlib
import json
import os
from http.client import IncompleteRead
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from snowball.budget import CallBudget, BudgetExhausted
from snowball.model_accounting import call_count
from snowball.responses_api import ENDPOINT, ResponsesClient, ResponsesFailure


TOOLS = [{'type': 'function', 'function': {
    'name': 'inspect', 'parameters': {'type': 'object', 'properties': {}},
}}]
SETTINGS = {'model': 'gpt-6-astra', 'effort': 'medium',
            'compact_threshold': 258400, 'max_output_tokens': 32768}


def created_event(response_id):
    body = json.dumps({'type': 'response.created',
                       'response': {'status': 'queued', 'id': response_id}}).encode()
    return b'event: response.created\r\ndata: ' + body + b'\r\n\r\n'


def photo(role, temporal_role, index):
    raw = b'image' + bytes([index])
    source = 'data:image/jpeg;base64,' + base64.b64encode(raw).decode()
    identity = {'observation_id': f'obs{index}', 'camera': 'left_arm',
                'temporal_role': temporal_role, 'sha256': hashlib.sha256(raw).hexdigest()}
    if temporal_role == 'robot_plan_preview':
        identity.update(plan_id='plan', source_RGB_sha256='rgb', public_geometry_sha256='geometry')
    return {'role': role, 'content': [
        {'type': 'text', 'text': 'view'},
        {'type': 'text', 'text': 'RGB_REFERENCE ' + json.dumps(identity)},
        {'type': 'image_url', 'image_url': {'url': source}},
    ]}, source


class ResponsesClientTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        auth = patch.dict(os.environ, {'OPENAI_API_KEY': 'test-only'})
        auth.start()
        self.addCleanup(auth.stop)
        self.budget = CallBudget(self.root / 'budget.jsonl', 4)
        self.requests = []
        self.compact = False
        self.status = 'completed'
        self.client = ResponsesClient(self.root, budget=self.budget, settings=SETTINGS)
        self.client._post = self.reply

    def reply(self, body, attempt, key):
        self.assertEqual(key, 'test-only')
        self.assertEqual(self.budget.view()['used'], len(self.requests) + 1)
        request = json.loads(body)
        self.requests.append(request)
        messages = [{'type': 'message', 'role': 'assistant', 'status': 'completed',
                     'content': [{'type': 'output_text', 'text': json.dumps({
                         'tool': 'inspect', 'arguments_json': '{}',
                     })}]}]
        if self.compact:
            messages.insert(0, {'type': 'compaction'})
        return {'id': 'resp_' + attempt, 'model': request['model'], 'status': self.status,
                'service_tier': request['service_tier'], 'reasoning': request['reasoning'],
                'previous_response_id': request.get('previous_response_id'), 'output': messages,
                'usage': {'input_tokens': 30, 'output_tokens': 10, 'total_tokens': 40,
                          'input_tokens_details': {'cached_tokens': 4},
                          'output_tokens_details': {'reasoning_tokens': 2}}}, 'req_' + attempt

    def test_actual_jpegs_delta_resident_contract_and_usage(self):
        observation, initial = photo('user', 'new_observation', 1)
        automatic = {'source': 'actor_next_question', 'answer': {'records': []}}
        observation['content'][0]['text'] += '\n<SNOWBALL_CONTEXT>\n' + json.dumps({
            'current_observation_id': 'obs1', 'automatic_experience': automatic,
        }) + '\n</SNOWBALL_CONTEXT>'
        messages = [{'role': 'system', 'content': 'robot contract'}, observation]
        self.client.knowledge_provider = lambda: {'latest_preparation': 'first'}
        first = self.client.complete(messages, TOOLS)
        expected = hashlib.sha256(json.dumps(automatic, sort_keys=True).encode()).hexdigest()
        self.assertEqual(self.client.last_delivery['automatic_experience_sha256'], expected)
        preview, second = photo('tool', 'robot_plan_preview', 2)
        messages.extend([first['choices'][0]['message'], preview])
        self.client.knowledge_provider = lambda: {'latest_preparation': 'second'}
        self.client.complete(messages, TOOLS)
        one, two = self.requests
        self.assertEqual(two['previous_response_id'], first['id'])
        self.assertIn('robot contract', two['instructions'])
        self.assertIn('"latest_preparation": "second"', two['instructions'])
        self.assertEqual(one['input'][0]['content'][-1]['image_url'], initial)
        self.assertEqual(two['input'][0]['content'][-1]['image_url'], second)
        self.assertEqual(len(two['input'][0]['content']), 3)
        self.assertEqual(json.loads(two['input'][0]['content'][0]['text'])['conversation'][0]['role'], 'tool')
        self.assertEqual(self.client.last_delivery['views'][0]['temporal_role'], 'robot_plan_preview')
        self.assertEqual(call_count(self.client.summary()), 2)
        self.assertEqual(self.client.summary()['usage_reported']['input_tokens'], 60)

    def test_compaction_invalidates_exact_old_question_and_manager_resets(self):
        messages = [{'role': 'tool', 'content': '{"decision_question":{"id":"dq1"}}'}]
        self.client.complete(messages, TOOLS)
        self.assertTrue(self.client.last_delivery['decision_question_retained'])
        messages.append({'role': 'user', 'content': 'New observation.'})
        self.compact = True
        self.client.complete(messages, TOOLS)
        self.assertFalse(self.client.last_delivery['decision_question_retained'])
        manager = ResponsesClient(self.root / 'management', budget=self.budget,
                                  role='manager', settings=SETTINGS)
        manager._post = self.reply
        for label in ('first', 'second'):
            manager.start_transaction()
            manager.complete([{'role': 'user', 'content': label}], TOOLS)
        self.assertNotIn('previous_response_id', self.requests[-1])
        self.assertNotIn('previous_response_id', self.requests[-2])
        with self.assertRaises(BudgetExhausted):
            manager.complete([], TOOLS)

    def test_incomplete_is_metered_and_never_returned_or_retried(self):
        messages = [{'role': 'user', 'content': 'Choose a tool.'}]
        self.status = 'incomplete'
        with self.assertRaises(ResponsesFailure):
            self.client.complete(messages, TOOLS)
        self.assertIsNone(self.client.last_delivery)
        self.assertEqual(self.client.summary()['native_failed_turns'], 1)
        self.assertEqual(self.client.summary()['usage_reported']['output_tokens'], 10)
        with self.assertRaises(ResponsesFailure):
            self.client.complete(messages, TOOLS)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.budget.view()['used'], 1)

    def test_timeout_is_unknown_and_budget_is_durable(self):
        with patch.object(self.client, '_post', side_effect=TimeoutError) as post:
            for _ in range(2):
                with self.assertRaises(ResponsesFailure):
                    self.client.complete([{'role': 'user', 'content': 'Choose a tool.'}], TOOLS)
            post.assert_called_once()
        self.assertEqual(self.client.summary()['outcome_unknown'], 1)
        self.assertEqual(self.budget.view()['used'], 1)

    def test_background_read_failure_recovers_original_response_without_new_post(self):
        class Reply(BytesIO):
            def __init__(self, result, request_id):
                super().__init__(json.dumps(result).encode())
                self.headers = {'x-request-id': request_id}

        class DropAfterAcceptance:
            headers = {'x-request-id': 'req_post'}

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return None

            def __iter__(self):
                yield b': keepalive\r\n'
                yield b'\r\n'
                yield from created_event(response_id).splitlines(keepends=True)
                raise IncompleteRead(b'unfinished output')

        self.client._post = ResponsesClient._post.__get__(self.client)
        methods = []
        response_id = 'resp_fixed_example'

        def serve(request, *, timeout):
            methods.append(request.get_method())
            if methods == ['POST']:
                body = json.loads(request.data)
                self.assertTrue(body['background'])
                self.assertTrue(body['stream'])
                self.assertEqual(self.budget.view()['used'], 1)
                return DropAfterAcceptance()
            self.assertEqual(request.full_url, ENDPOINT + '/' + response_id)
            directory = self.root / 'responses' / self.client.last_attempt_id
            self.assertEqual(json.loads((directory / 'response_acceptance.json').read_text())['response_id'],
                             response_id)
            if len(methods) == 2:
                raise IncompleteRead(b'invalid partial body')
            result, _ = self.reply(b'{"model":"gpt-6-astra","service_tier":"default","reasoning":{"effort":"medium"}}',
                                   'irrelevant', 'test-only')
            result['id'] = response_id
            return Reply(result, 'req_get')

        with patch.object(self.client._opener, 'open', side_effect=serve), patch('time.sleep'):
            decision = self.client.complete([{'role': 'user', 'content': 'Inspect.'}], TOOLS)
        self.assertEqual(decision['id'], response_id)
        self.assertEqual(methods, ['POST', 'GET', 'GET'])
        summary = self.client.summary()
        self.assertEqual((summary['model_attempts'], summary['retrieval_requests'], summary['http_attempts']), (1, 2, 3))
        terminal = json.loads((self.root / 'responses_calls.jsonl').read_text().splitlines()[-1])
        self.assertEqual((terminal['state'], terminal['request_id']), ('turn_complete', 'req_post'))

    def test_background_get_rejection_preserves_unknown_provider_outcome(self):
        class Queued(BytesIO):
            headers = {'x-request-id': 'req_post'}

        self.client._post = ResponsesClient._post.__get__(self.client)
        queued = Queued(created_event('resp_pending'))
        failed_get = HTTPError(ENDPOINT + '/resp_pending', 401, 'Unauthorized',
                               {'x-request-id': 'req_get'}, BytesIO())
        with patch.object(self.client._opener, 'open', side_effect=[queued, failed_get]) as requests, patch('time.sleep'):
            with self.assertRaises(ResponsesFailure):
                self.client.complete([{'role': 'user', 'content': 'Inspect.'}], TOOLS)
            self.assertEqual(requests.call_count, 2)
        terminal = json.loads((self.root / 'responses_calls.jsonl').read_text().splitlines()[-1])
        self.assertEqual(terminal['response_id'], 'resp_pending')
        self.assertEqual(terminal['request_id'], 'req_post')
        self.assertEqual(terminal['state'], 'outcome_unknown')
        self.assertEqual(self.client.summary()['native_failed_turns'], 0)
        self.assertIsNone(self.client.last_delivery)

    def test_truncated_created_event_never_retries_the_post(self):
        class Truncated(BytesIO):
            headers = {'x-request-id': 'req_post'}

        self.client._post = ResponsesClient._post.__get__(self.client)
        broken = Truncated(created_event('resp_unconfirmed')[:-2])
        with patch.object(self.client._opener, 'open', return_value=broken) as requests:
            for _ in range(2):
                with self.assertRaises(ResponsesFailure):
                    self.client.complete([{'role': 'user', 'content': 'Inspect.'}], TOOLS)
            requests.assert_called_once()
        directory = self.root / 'responses' / self.client.last_attempt_id
        self.assertFalse((directory / 'response_acceptance.json').exists())
        terminal = json.loads((self.root / 'responses_calls.jsonl').read_text().splitlines()[-1])
        self.assertEqual((terminal['state'], terminal['request_id']), ('outcome_unknown', 'req_post'))
        self.assertEqual(self.budget.view()['used'], 1)


if __name__ == '__main__':
    unittest.main()
