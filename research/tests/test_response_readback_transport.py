"""Cut real loopback sockets at the boundaries of the audited Responses client."""

from contextlib import contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from threading import Thread
import time
import unittest
from unittest.mock import patch

from snowball.budget import CallBudget
from snowball.transport.openai_responses import (
    OpenAIResponsesClient, ResponsesFailure, verified_host_commit, verified_response_acceptance,
)
from snowball.transport.providers import ModelSettings


TOOLS = [{'type': 'function', 'function': {
    'name': 'report', 'description': 'Return a public note',
    'parameters': {'type': 'object', 'properties': {'note': {'type': 'string'}}},
}}]


@contextmanager
def provider(*, cut_creation, inline_archive=None):
    requests = []
    output = {'type': 'message', 'role': 'assistant', 'status': 'completed', 'content': [
        {'type': 'output_text', 'text': json.dumps({'tool': 'report', 'arguments_json': '{"note":"visible"}'})},
    ]}
    result = {
        'id': 'resp_loopback', 'model': 'gpt-6-astra', 'service_tier': 'default',
        'status': 'completed', 'incomplete_details': None, 'output': [output],
        'usage': {'input_tokens': 9, 'output_tokens': 2, 'total_tokens': 11},
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def cut_connection(self):
            self.connection.shutdown(socket.SHUT_RDWR)
            self.close_connection = True

        def send(self, content_type, raw):
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            raw = self.rfile.read(int(self.headers['Content-Length']))
            requests.append(('POST', self.path, sha256(raw).hexdigest()))
            if cut_creation:
                self.cut_connection()
                return
            created = {'type': 'response.created', 'response': {'id': 'resp_loopback', 'status': 'queued'}}
            first = f'data: {json.dumps(created)}\n\n'.encode()
            if inline_archive is None:
                self.send('text/event-stream', first)
                return
            terminal = {'type': 'response.completed', 'response': result}
            last = f'data: {json.dumps(terminal)}\n\ndata: [DONE]\n\n'.encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(first) + len(last)))
            self.end_headers()
            self.wfile.write(first)
            self.wfile.flush()
            attempt = self.headers['X-Client-Request-Id']
            receipt = inline_archive / 'api' / attempt / 'response_acceptance.json'
            deadline = time.monotonic() + 2
            while not receipt.is_file() and time.monotonic() < deadline:
                time.sleep(0.01)
            if receipt.is_file():
                self.wfile.write(last)
            else:
                self.cut_connection()

        def do_GET(self):
            requests.append(('GET', self.path, None))
            if len(requests) == 2:
                self.cut_connection()
                return
            self.send('application/json', json.dumps(result).encode())

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01}, daemon=True)
        thread.start()
        try:
            yield f'http://127.0.0.1:{server.server_port}/v1', requests
        finally:
            server.shutdown()
            thread.join()


class SocketReadbackTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.budget = CallBudget(self.root / 'allowance.jsonl', 3)
        proxy = patch.dict('os.environ', {'NO_PROXY': '127.0.0.1', 'no_proxy': '127.0.0.1'})
        self.addCleanup(proxy.stop)
        proxy.start()

    def client(self, endpoint, *, inline=False):
        settings = ModelSettings('openai_responses', 'gpt-6-astra', 'medium', 'default',
                                 base_url=endpoint, background=not inline, inline_stream=inline)
        actor = OpenAIResponsesClient(self.root, settings=settings, role='policy',
                                      budget=self.budget, timeout=12, api_key='loopback-key')
        self.addCleanup(actor.close)
        return actor

    def last_call(self):
        return json.loads((self.root / 'api_calls.jsonl').read_text().splitlines()[-1])

    def test_actual_http_client_does_not_repost_when_headers_are_lost(self):
        with provider(cut_creation=True) as (endpoint, requests):
            actor = self.client(endpoint)
            messages = [{'role': 'user', 'content': 'Read the public evidence.'}]
            for _ in range(2):
                with self.assertRaises(ResponsesFailure):
                    actor.complete(messages, TOOLS)
            with self.assertRaisesRegex(ResponsesFailure, 'existing API role'):
                self.client(endpoint)
            row = self.last_call()
            self.assertEqual(row['state'], 'outcome_unknown')
            self.assertNotIn('response_id', row)
            self.assertEqual(self.budget.view()['used'], 1)
            self.assertEqual(requests, [('POST', '/v1/responses', row['wire_sha256'])])

    def test_actual_http_client_reads_same_id_after_socket_loss(self):
        with provider(cut_creation=False) as (endpoint, requests):
            actor = self.client(endpoint)
            reply = actor.complete([{'role': 'user', 'content': 'Read the public evidence.'}], TOOLS)
            self.assertEqual(reply['id'], 'resp_loopback')
            row = self.last_call()
            self.assertEqual(self.budget.view()['used'], 1)
            self.assertTrue(verified_host_commit(self.root, row))
            self.assertEqual(requests, [('POST', '/v1/responses', row['wire_sha256']),
                                        ('GET', '/v1/responses/resp_loopback', None),
                                        ('GET', '/v1/responses/resp_loopback', None)])

    def test_inline_terminal_arrives_on_the_post_after_durable_acceptance(self):
        with provider(cut_creation=False, inline_archive=self.root) as (endpoint, requests):
            actor = self.client(endpoint, inline=True)
            reply = actor.complete([{'role': 'user', 'content': 'Read the public evidence.'}], TOOLS)
            row = self.last_call()
            self.assertEqual(verified_response_acceptance(self.root, row)['response_id'], reply['id'])
            self.assertTrue(verified_host_commit(self.root, row))
            self.assertEqual(self.budget.view()['used'], 1)
            self.assertEqual(requests, [('POST', '/v1/responses', row['wire_sha256'])])
