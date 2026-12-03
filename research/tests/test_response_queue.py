"""An accepted provider response can finish after the former ten-minute limit."""
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from snowball.budget import CallBudget
from snowball.responses_api import ENDPOINT, ResponsesClient


class Reply(BytesIO):
    headers = {'x-request-id': 'req_retrieval'}


class BackgroundQueue(TestCase):
    def test_confirmed_cancellation_allows_one_metered_replacement(self):
        elapsed = 0.0
        created = []
        methods = []
        tools = [{'type': 'function', 'function': {
            'name': 'inspect', 'parameters': {'type': 'object', 'properties': {}},
        }}]
        with TemporaryDirectory() as scratch, patch.dict('os.environ', {'OPENAI_API_KEY': 'test-only'}):
            root = Path(scratch)
            budget = CallBudget(root / 'budget.jsonl', 2)
            client = ResponsesClient(root, budget=budget, timeout=1800, settings={
                'model': 'gpt-6-astra', 'effort': 'medium',
                'compact_threshold': 258400, 'max_output_tokens': 32768,
                'queue_recovery_seconds': 60,
            })

            def sleep(seconds):
                nonlocal elapsed
                elapsed += seconds

            def reply(request, *, timeout):
                method, url = request.get_method(), request.full_url
                methods.append((method, url))
                if method == 'POST' and url == ENDPOINT:
                    response_id = f'resp_generation_{len(created)}'
                    created.append(response_id)
                    body = {'type': 'response.created', 'response': {'id': response_id, 'status': 'queued'}}
                    return Reply(b'data: ' + json.dumps(body).encode() + b'\n\n')
                result = {
                    'id': created[-1], 'model': 'gpt-6-astra', 'service_tier': 'default',
                    'previous_response_id': None, 'reasoning': {'effort': 'medium'},
                }
                if method == 'POST':
                    self.assertEqual(url, ENDPOINT + '/resp_generation_0/cancel')
                    self.assertGreaterEqual(elapsed, 60)
                    self.assertEqual(budget.view()['used'], 1)
                    result['status'] = 'cancelled'
                elif len(created) == 1:
                    result['status'] = 'queued'
                else:
                    result.update(status='completed', usage={
                        'input_tokens': 5, 'output_tokens': 5, 'total_tokens': 10,
                        'input_tokens_details': {}, 'output_tokens_details': {},
                    }, output=[{'type': 'message', 'role': 'assistant', 'status': 'completed',
                                'content': [{'type': 'output_text',
                                             'text': '{"tool":"inspect","arguments_json":"{}"}'}]}])
                return Reply(json.dumps(result).encode())

            with patch('snowball.transport.background_responses.time.monotonic', side_effect=lambda: elapsed), \
                    patch('snowball.transport.background_responses.time.sleep', side_effect=sleep), \
                    patch.object(client._opener, 'open', side_effect=reply):
                result = client.complete([{'role': 'user', 'content': 'Inspect.'}], tools)
            self.assertEqual(result['id'], 'resp_generation_1')
            self.assertEqual(budget.view()['used'], 2)
            self.assertEqual([url for m, url in methods if m == 'POST'],
                             [ENDPOINT, ENDPOINT + '/resp_generation_0/cancel', ENDPOINT])
            summary = client.summary()
            self.assertEqual((summary['model_attempts'], summary['native_failed_turns'],
                              summary['queue_cancellation_requests'], summary['outcome_unknown']), (2, 1, 1, 0))

    def test_same_response_survives_long_provider_queue(self):
        elapsed = 0.0
        response_id = 'resp_existing'
        with TemporaryDirectory() as scratch, patch.dict('os.environ', {'OPENAI_API_KEY': 'test-only'}):
            client = ResponsesClient(Path(scratch), timeout=1800, settings={
                'model': 'gpt-6-astra', 'effort': 'medium',
                'compact_threshold': 258400, 'max_output_tokens': 32768,
            })

            def sleep(seconds):
                nonlocal elapsed
                elapsed += seconds

            def retrieve(request, *, timeout):
                self.assertEqual(request.get_method(), 'GET')
                self.assertEqual(request.full_url, f'{ENDPOINT}/{response_id}')
                self.assertLessEqual(timeout, 20)
                status = 'completed' if elapsed >= 721 else 'queued'
                return Reply(json.dumps({'id': response_id, 'status': status}).encode())

            with patch('snowball.transport.background_responses.time.monotonic', side_effect=lambda: elapsed), \
                    patch('snowball.transport.background_responses.time.sleep', side_effect=sleep), \
                    patch.object(client._opener, 'open', side_effect=retrieve) as opened:
                got = client._poll_response(response_id, 'req_create', 'attempt', 'test-only', 1800)
            self.assertEqual(got, {'id': response_id, 'status': 'completed'})
            self.assertGreater(elapsed, 600)
            self.assertLess(opened.call_count, 75)
