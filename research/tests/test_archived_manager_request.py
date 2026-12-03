"""Keep native acceptance and the local publication boundary distinct."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import httpx

from snowball.budget import CallBudget
from snowball.management.archived_request import audit_request
from snowball.trace import RunTrace
from snowball.transport.openai_responses import OpenAIResponsesClient, ResponsesFailure
from snowball.transport.providers import model_settings


TOOLS = [
    {'type': 'function', 'function': {'name': name, 'description': 'Record public evidence',
     'parameters': {'type': 'object', 'properties': {}}}}
    for name in ('read_trajectory', 'publish_materials')
]


class ArchivedManagerRequestTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.run = Path(temporary.name) / 'episode'
        self.trace = RunTrace(self.run, {'manager_transport': 'openai_responses'})
        self.calls = 0
        self.timeout = False
        self.first_tool = 'read_trajectory'
        self.first_arguments = '{}'

        def respond(request):
            self.calls += 1
            if self.timeout:
                raise httpx.ReadTimeout('The response was not observed')
            payload = json.loads(request.content)
            tool = self.first_tool if self.calls == 1 else 'publish_materials'
            arguments = self.first_arguments if self.calls == 1 else '{}'
            return httpx.Response(200, headers={'x-request-id': f'audit-{self.calls}'}, json={
                'id': f'resp_audit{self.calls}', 'status': 'completed', 'model': payload['model'],
                'service_tier': 'fast', 'previous_response_id': payload.get('previous_response_id'),
                'usage': {'input_tokens': 8, 'output_tokens': 5, 'total_tokens': 13,
                          'input_tokens_details': {'cached_tokens': 0},
                          'output_tokens_details': {'reasoning_tokens': 0}},
                'output': [{'type': 'message', 'role': 'assistant', 'status': 'completed', 'content': [
                    {'type': 'output_text', 'text': json.dumps({'tool': tool, 'arguments_json': arguments})}
                ]}],
            })

        http = httpx.Client(transport=httpx.MockTransport(respond))
        self.addCleanup(http.close)
        self.budget = CallBudget(self.run / 'manager.jsonl', 6)
        self.client = OpenAIResponsesClient(
            self.run / 'management', role='manager',
            budget=self.budget, http=http,
            settings=model_settings({
                'model_transport': 'openai_responses', 'primary': {}, 'manager': {},
            })['manager'],
        )
        request = {'purpose': 'prepare', 'question': 'Find public source intervals',
                   'operator_clarifications': {}, 'expected_version': 0}
        self.request = self.trace.event('management_request', request)['id']
        self.messages = [{'role': 'user', 'content': json.dumps(
            {key: value for key, value in request.items() if key != 'operator_clarifications'}
        )}]

    def read_intervals(self, *, reported=4):
        choice = self.client.complete(self.messages, TOOLS)['choices'][0]['message']
        attempt = choice['tool_calls'][0]['id']
        self.record(attempt, 'read_trajectory', {'count': reported})
        self.messages.extend([
            choice, {'role': 'tool', 'tool_call_id': attempt, 'content': json.dumps({'count': 4})},
        ])
        return attempt

    def record(self, attempt, tool, result):
        return self.trace.event('manager_tool_result', {
            'request': self.request, 'native_call_id': attempt, 'tool': tool,
            'arguments': {}, 'result': result,
        })

    def test_public_rejection_preserves_a_later_publication(self):
        self.first_tool = 'publish_materials'
        self.first_arguments = '{} }'
        reply = self.client.complete(self.messages, TOOLS)['choices'][0]['message']
        rejected = self.client.last_attempt_id
        reason = 'Extra data: line 1 column 4 (char 3)'
        result = {'status': 'NEEDS_WORK', 'reason': reason}
        with self.assertRaisesRegex(ValueError, 'matching public rejection'):
            audit_request(self.run, self.request, pending_attempt=rejected)
        self.record(rejected, 'publish_materials', result)
        self.messages.extend([
            reply, {'role': 'tool', 'tool_call_id': rejected, 'content': json.dumps(result)},
        ])
        self.client.complete(self.messages, TOOLS)
        publication = self.trace.event('manager_group_publication', {
            'status': 'PASS', 'complete': True, 'version': 1,
            'purpose': 'prepare', 'question': 'Find public source intervals',
        })['id']
        self.record(self.client.last_attempt_id, 'publish_materials',
                    {'status': 'PASS', 'complete': True, 'version': 1, 'publication': publication})
        audit = audit_request(self.run, self.request)
        self.assertEqual(audit['turns'][0]['argument_rejection'], reason)
        self.assertEqual(audit['confirmed_publications'], [publication])
        self.assertEqual(self.budget.view()['used'], 2)

    def test_transport_rejected_arguments_are_not_a_pending_host_reply(self):
        self.first_arguments = '[]'
        with self.assertRaises(ResponsesFailure):
            self.client.complete(self.messages, TOOLS)
        with self.assertRaisesRegex(ValueError, 'lacks a confirmed native completion'):
            audit_request(self.run, self.request, pending_attempt=self.client.last_attempt_id)

    def test_invalid_arguments_cannot_be_credited_as_a_publication(self):
        self.first_tool = 'publish_materials'
        self.first_arguments = '{} }'
        self.client.complete(self.messages, TOOLS)
        self.record(self.client.last_attempt_id, self.first_tool, {'status': 'PASS'})
        with self.assertRaisesRegex(ValueError, 'matching public rejection'):
            audit_request(self.run, self.request)

    def test_accepted_final_reply_can_be_identified_before_local_commit(self):
        read = self.read_intervals()
        self.client.complete(self.messages, TOOLS)
        pending = self.client.last_attempt_id
        with self.assertRaisesRegex(ValueError, 'complete native sequence'):
            audit_request(self.run, self.request)
        audit = audit_request(self.run, self.request, pending_attempt=pending)
        self.assertEqual([row['attempt'] for row in audit['turns']], [read, pending])
        self.assertEqual([row['public_tool_result'] for row in audit['turns']], [True, False])
        self.assertEqual(audit['confirmed_publications'], [])

        publication = self.trace.event('manager_group_publication', {
            'status': 'PASS', 'complete': True, 'version': 1,
            'purpose': 'prepare', 'question': 'Find public source intervals',
        })['id']
        self.record(pending, 'publish_materials',
                    {'status': 'PASS', 'complete': True, 'version': 1, 'publication': publication})
        self.assertEqual(audit_request(self.run, self.request)['confirmed_publications'], [publication])
        self.assertEqual((self.calls, self.budget.view()['used']), (2, 2))

    def test_mismatched_delivery_cannot_authorize_later_reply(self):
        self.read_intervals(reported=9)
        self.client.complete(self.messages, TOOLS)
        with self.assertRaisesRegex(ValueError, 'previous tool result'):
            audit_request(self.run, self.request, pending_attempt=self.client.last_attempt_id)

    def test_unknown_outcome_cannot_be_an_accepted_pending_reply(self):
        self.read_intervals()
        self.timeout = True
        with self.assertRaises(ResponsesFailure):
            self.client.complete(self.messages, TOOLS)
        with self.assertRaisesRegex(ValueError, 'lacks a confirmed native completion'):
            audit_request(self.run, self.request, pending_attempt=self.client.last_attempt_id)

    def test_unknown_later_attempt_prevents_treating_earlier_reply_as_pending(self):
        reply = self.client.complete(self.messages, TOOLS)['choices'][0]['message']
        attempt = self.client.last_attempt_id
        self.messages.extend([reply, {'role': 'tool', 'tool_call_id': attempt, 'content': '{}'}])
        self.timeout = True
        with self.assertRaises(ResponsesFailure):
            self.client.complete(self.messages, TOOLS)
        with self.assertRaisesRegex(ValueError, 'Another native attempt'):
            audit_request(self.run, self.request, pending_attempt=attempt)

    def test_publication_payload_must_match_the_host_result(self):
        self.read_intervals()
        self.client.complete(self.messages, TOOLS)
        publication = self.trace.event('manager_group_publication', {
            'status': 'PASS', 'complete': True, 'version': 1, 'answer': 'Original answer',
            'purpose': 'prepare', 'question': 'Find public source intervals',
        })['id']
        self.record(self.client.last_attempt_id, 'publish_materials', {
            'status': 'PASS', 'complete': True, 'version': 1, 'answer': 'Different answer',
            'publication': publication,
        })
        with self.assertRaisesRegex(ValueError, 'differs from the recorded manager result'):
            audit_request(self.run, self.request)
