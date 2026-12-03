"""Exercise inline Responses acceptance, completion and refusal to replay."""

import base64
from dataclasses import replace
from hashlib import sha256
import json
import unittest

import httpx

from snowball.native_usage import reported_total
from snowball.transport.configure import configure_models
from snowball.transport.openai_responses import (
    ResponsesFailure, verified_host_commit, verified_request_archive, verified_response_acceptance,
)
from snowball.transport.providers import model_settings
import test_openai_responses as fixture


def event(kind, response):
    return f'event: {kind}\ndata: {json.dumps({"type": kind, "response": response})}\n\n'.encode()


class Chunks(httpx.SyncByteStream):
    def __init__(self, iterator):
        self.iterator = iterator

    def __iter__(self):
        yield from self.iterator


class InlineResponsesTests(unittest.TestCase):
    setUp = fixture.ResponsesTests.setUp
    client = fixture.ResponsesTests.client
    answer = fixture.ResponsesTests.answer

    def inline(self, handler, *, alias=None):
        return self.client(handler, settings=replace(fixture.SETTINGS['primary'], inline_stream=True,
                                                     reported_model=alias))

    def last(self):
        return json.loads((self.root/'api_calls.jsonl').read_text().splitlines()[-1])

    def test_inline_binds_original_stream_and_preserves_parent_and_image_scope(self):
        alias = 'vendor/gpt-6-astra'

        def answer(request):
            response = self.answer(request).json()
            response['model'] = alias
            current = self.last()
            folder = self.root/'api'/current['attempt_id']

            def body():
                yield b': keepalive\n\n'
                yield event('response.created', {'id': response['id'], 'status': 'in_progress'})
                self.assertEqual(self.last()['phase'], 'inline_accepted')
                self.assertTrue((folder/'response_acceptance.json').is_file())
                self.assertEqual(verified_response_acceptance(self.root, self.last())['response_id'], response['id'])
                yield event('response.completed', response)
                yield b'data: [DONE]\n\n'

            return httpx.Response(200, headers={'Content-Type':'text/event-stream','x-request-id':'inline'},
                                  stream=Chunks(body()))

        actor = self.inline(answer, alias=alias)
        jpeg = b'\xff\xd8\xff\xd9'
        digest = sha256(jpeg).hexdigest()
        ref = {'observation_id':'fixture:e000001','camera':'cam_head','temporal_role':'new_observation',
               'sha256':digest}
        messages = [{'role':'user','content':[
            {'type':'text','text':'RGB_REFERENCE '+json.dumps(ref)},
            {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(jpeg).decode()}},
        ]}]
        first = actor.complete(messages,fixture.TOOLS)
        message = first['choices'][0]['message']
        identifier = message['tool_calls'][0]['id']
        messages.extend([message,{'role':'tool','tool_call_id':identifier,'content':'Read-only host receipt'}])
        actor.complete(messages,fixture.TOOLS)
        self.assertEqual([req.method for req,_ in self.requests],['POST','POST'])
        original, new = [body for _,body in self.requests]
        self.assertIs(original['stream'], True)
        self.assertIs(original['background'], False)
        self.assertIn('image_url', original['input'][0]['content'][1])
        self.assertEqual(len(new['input'][0]['content']),1)
        self.assertEqual(new['previous_response_id'],first['id'])
        self.assertIn('Read-only host receipt',new['input'][0]['content'][0]['text'])
        completed = [row for line in (self.root/'api_calls.jsonl').read_text().splitlines()
                     if (row:=json.loads(line))['state']=='turn_complete']
        self.assertEqual(len(completed),2)
        for row in completed:
            self.assertTrue(verified_host_commit(self.root,row))
            self.assertTrue(verified_request_archive(self.root,row['attempt_id']))
            self.assertEqual(row['reported_model'],alias)
        self.assertEqual(reported_total(actor.summary()),74)
        self.assertEqual(actor.budget.view()['used'],2)
        for path in self.root.rglob('*.json'):
            self.assertNotIn('"opaque"',path.read_text())
        terminal = self.root/'api'/actor.last_attempt_id/'response_stream_terminal.json'
        terminal.write_bytes(terminal.read_bytes()+b' ')
        self.assertFalse(verified_host_commit(self.root,completed[-1]))

    def test_cut_after_creation_retains_one_debit_and_only_the_accepted_id(self):
        received = []

        def provider(request):
            received.append(request.method)

            def body():
                yield event('response.created', {'id': 'resp_accepted','status':'in_progress'})
                raise httpx.ReadError('Fixture connection loss')

            return httpx.Response(200, headers={'content-type':'text/event-stream'}, stream=Chunks(body()))

        actor = self.inline(provider)
        messages = [{'role':'user','content':'Observe'}]
        for _ in range(2):
            with self.assertRaises(ResponsesFailure):
                actor.complete(messages,fixture.TOOLS)
        self.assertEqual(received,['POST'])
        self.assertEqual(actor.budget.view()['used'],1)
        row = self.last()
        self.assertEqual(row['state'],'outcome_unknown')
        self.assertEqual(verified_response_acceptance(self.root,row)['response_id'],'resp_accepted')
        self.assertFalse(verified_host_commit(self.root,row))
        self.assertFalse((self.root/'api'/actor.last_attempt_id/'host_reply_committed.json').exists())

    def test_mixed_or_wrong_terminal_response_never_reaches_the_host(self):
        original = self.root
        for mode in ('wrong_terminal', 'two_terminals', 'failed', 'readback_without_stream'):
            with self.subTest(mode=mode):
                self.root = original/mode

                def provider(request):
                    response = self.answer(request).json()
                    if mode == 'readback_without_stream':
                        return httpx.Response(200,json=response)
                    created = event('response.created',{'id':response['id'],'status':'in_progress'})
                    if mode == 'wrong_terminal':
                        response['id'] = 'resp_wrong'
                    if mode == 'failed':
                        response['status'] = 'failed'
                    terminal = event('response.failed' if mode=='failed' else 'response.completed',response)
                    return httpx.Response(200, headers={'content-type':'text/event-stream'},
                                          content=created+terminal*(2 if mode=='two_terminals' else 1))

                actor = self.inline(provider)
                with self.assertRaises(ResponsesFailure):
                    actor.complete([{'role':'user','content':'Observe'}],fixture.TOOLS)
                self.assertIsNone(actor.last_delivery)
                self.assertEqual(actor.budget.view()['used'],1)
                self.assertFalse(verified_host_commit(self.root,self.last()))

    def test_inline_draft_pins_the_mode_and_provider_reported_model(self):
        config = {'primary': {'api': {'inline_stream':True,'reported_model':'vendor/gpt-6-astra'}}}
        prepared = configure_models(config)
        role = model_settings(prepared)['primary']
        self.assertTrue(role.inline_stream)
        self.assertEqual(role.reported_model,'vendor/gpt-6-astra')
        self.assertEqual(configure_models(prepared),prepared)
        self.assertNotIn('inline_stream', configure_models({})['primary']['api'])
        for invalid in ({'background':True,'inline_stream':True}, {'inline_stream':'true'},
                        {'reported_model':'incorrect identity'}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                configure_models({'primary':{'api':invalid}})


if __name__ == '__main__':
    unittest.main()
