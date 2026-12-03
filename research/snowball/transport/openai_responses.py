"""OpenAI Responses transport for the episode's existing host-tool contract."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
import uuid

import httpx

from ..budget import BudgetExhausted
from ..information import model_messages
from ..trace import append, write_once
from .delivery import native_delivery
from .inputs import archive_input
from .request import prepare_request
from .response_readback import read_created_response, retrieve_response
from .response_stream import read_inline_response
from .responses_archive import (
    summarize_api_role as summarize_api_role,
    verified_host_commit as verified_host_commit,
    verified_request_archive as verified_request_archive,
    verified_response_acceptance as verified_response_acceptance,
)
from .responses_wire import (
    ResponsesFailure as ResponsesFailure,
    encode_payload as _encode_wire,
    parse_visible_tool as _visible_tool,
    public_response as _public_response,
    reported_error as _error_info,
    response_payload as response_payload,
    response_usage as response_usage,
)


class OpenAIResponsesClient:
    """One provider response chain per actor episode or manager transaction."""

    def __init__(self, root, *, settings, role, budget, api_key=None, timeout=600, http=None):
        if settings.background and settings.inline_stream:
            raise ValueError('Choose one Responses streaming mode per role')
        self.root = Path(root)
        self.settings = settings
        self.role = role
        self.budget = budget
        self.timeout = timeout
        self.model, self.effort, self.service_tier = settings.model, settings.effort, settings.tier
        self.endpoint = settings.base_url + '/responses'
        contract = self.root / 'api_role_contract.json'
        if contract.exists() or budget.view()['used'] or (self.root/'api_calls.jsonl').exists():
            raise ResponsesFailure('An existing API role requires reconciliation before another client can start')
        self._role_contract = {
            'transport': 'openai_responses', 'endpoint': self.endpoint, 'role': role,
            'model': settings.model, 'effort': settings.effort, 'requested_service_tier': settings.tier,
            'compact_threshold': settings.compact_threshold, 'max_output_tokens': settings.max_output_tokens,
            'store': True,
        }
        if settings.background:
            self._role_contract['background'] = True
        if settings.inline_stream:
            self._role_contract['inline_stream'] = True
        if settings.reported_model:
            self._role_contract['reported_model'] = settings.reported_model
        try:
            self._role_contract_sha256 = write_once(contract, {
                **self._role_contract, 'allowance': budget.view()['limit'],
            })
        except FileExistsError:
            raise ResponsesFailure('Another client owns this API role') from None
        self._owns_http = http is None
        self.http = http if http is not None else httpx.Client(
            headers={'Authorization': f'Bearer {api_key}'}, timeout=httpx.Timeout(timeout, connect=20),
            follow_redirects=False,
        )
        self.workspace = self.root / f'{role}_workspace'
        self.workspace.mkdir(parents=True, exist_ok=True, mode=0o700)
        (self.workspace / 'images').mkdir(exist_ok=True)
        self.knowledge_provider = None
        self.operator_contract = None
        self._automatic_repeat = None
        self._automatic_statement_input = None
        self._decision_question_input = None
        self._failed = False
        self._returned_ids = set()
        self._reset_chain()

    def close(self):
        if self._owns_http:
            self.http.close()

    def _reset_chain(self):
        self.session_id = uuid.uuid4().hex
        self.last_attempt_id = None
        self.last_delivery = None
        self._previous_response_id = None
        self._previous_attempt = None
        self._messages = None
        self._host_prefix = ()
        self._submitted = 0
        self._host_system = ''
        self._decision_question_input = None
        self._seen_question_ids = set()

    def start_transaction(self):
        if self.role != 'manager' or self._failed:
            raise ResponsesFailure('A new transaction requires a healthy manager')
        self._reset_chain()

    def _state(self, attempt, state, **fields):
        append(self.root / 'api_calls.jsonl', {
            'attempt_id': attempt, 'state': state, 'role': self.role,
            'model': self.model, 'effort': self.effort, 'requested_service_tier': self.service_tier,
            'session_id': self.session_id, 'time': time.time(), **fields,
        })

    def _prepare(self, messages, tools, directory):
        if self._messages is not None and messages is not self._messages:
            raise ResponsesFailure('The original host conversation must own the Responses chain')
        if len(messages) < self._submitted or any(
                before is not after for before, after in zip(self._host_prefix, messages)):
            raise ResponsesFailure('The submitted host conversation prefix changed')
        tail = messages[self._submitted:]
        receipts = [message.get('tool_call_id') for message in tail if message.get('role') == 'tool']
        if receipts != ([self._previous_attempt] if self._previous_attempt else []):
            raise ResponsesFailure('The new host receipt must match the preceding accepted attempt')
        messages[self._submitted:] = model_messages(tail)
        inputs = directory / 'input'
        inputs.mkdir()
        history, images = archive_input(
            messages, inputs, start=self._submitted, role=self.role, workspace=self.workspace,
            session_id=self.session_id, failure=ResponsesFailure,
        )
        request = prepare_request(self, messages, tools, history, images, inputs)
        schema = json.loads((inputs / 'schema.json').read_text())
        body = _encode_wire(response_payload(
            self.settings, prompt=request.prompt, instructions=request.instructions, schema=schema,
            images=images, previous_response_id=self._previous_response_id,
        ))
        wire_sha = hashlib.sha256(body).hexdigest()
        manifest = (inputs / 'image_manifest.json').read_bytes()
        write_once(directory / 'invocation.json', {
            **self._role_contract, 'role_contract_sha256': self._role_contract_sha256,
            'native_session_id': self.session_id, 'previous_response_id': self._previous_response_id,
            'prompt_sha256': request.prompt_sha256, 'request_sha256': wire_sha,
            'image_manifest_sha256': hashlib.sha256(manifest).hexdigest(),
            'previous_host_attempt': self._previous_attempt,
            'image_sha256s': [image.stem for image in images],
        })
        return request, body, wire_sha, manifest

    def _delivery(self, attempt, native, manifest, request):
        return native_delivery(attempt, self.session_id, native, manifest, request, self._seen_question_ids)

    def _matches_response_identity(self, data, effort):
        response_id = data.get('id')
        valid_tiers = {'fast', 'priority'} if self.service_tier == 'priority' else {self.service_tier}
        return (isinstance(response_id, str) and response_id.startswith('resp_')
                and data.get('previous_response_id') == self._previous_response_id
                and response_id not in self._returned_ids
                and data.get('model') == (self.settings.reported_model or self.model)
                and (effort is None or effort == self.effort)
                and (self.service_tier == 'auto' or data.get('service_tier') in valid_tiers))

    def _background_failure(self, response, data, native, effort):
        """Identify a clean native rejection of the original accepted response."""
        if (not self.settings.background or not native.get('acceptance_sha256')
                or native.get('readback_http_status') != 200 or data.get('id') != native.get('response_id')
                or data.get('status') != 'failed' or data.get('output') != []
                or data.get('incomplete_details') is not None or not self._matches_response_identity(data, effort)):
            return {}
        error = _error_info(response)
        return error if error.get('code') else {}

    def _read(self, response, native, directory):
        native.setdefault('http_status', response.status_code)
        native.setdefault('request_id', response.headers.get('x-request-id'))
        native['provider_response_sha256'] = hashlib.sha256(response.content).hexdigest()
        if not response.is_success:
            native['provider_error'] = _error_info(response)
            native['state'] = ('turn_failed' if 400 <= response.status_code < 500 and response.status_code != 408
                               and native['provider_error'] else 'outcome_unknown')
            raise ResponsesFailure(f'Responses HTTP {response.status_code}')
        data = response.json()
        public = _public_response(data)
        reasoning = data.get('reasoning')
        effort = reasoning.get('effort') if isinstance(reasoning, dict) else None
        failure = self._background_failure(response, data, native, effort)
        if failure:
            public['error'] = failure
        native['public_response_sha256'] = write_once(directory / 'provider_public_response.json', public)
        native.update(
            response_id=data.get('id'), response_status=data.get('status'), reported_model=data.get('model'),
            reported_service_tier=data.get('service_tier'), reported_effort=effort,
            usage=response_usage(data.get('usage')),
        )
        if failure:
            native.update(state='turn_failed', provider_error=failure, failure_source='background_readback')
        if data.get('status') != 'completed':
            raise ResponsesFailure('Responses turn did not complete')
        native['state'] = 'turn_rejected'
        if (self.settings.background or self.settings.inline_stream) and data.get('incomplete_details') is not None:
            raise ResponsesFailure('Completed Responses reply includes an incomplete-result marker')
        if not self._matches_response_identity(data, effort):
            raise ResponsesFailure('Provider response identity or service tier differs from the request')
        native['output_types'] = [item['type'] for item in data['output']]
        return data

    def _accept_stream(self, attempt, initial, native, directory, *, inline=False):
        receipt = {
            'attempt_id': attempt, 'session_id': self.session_id, 'endpoint': self.endpoint,
            'response_id': initial['id'], 'initial_status': initial.get('status'),
            'request_id': native['request_id'], 'http_status': native['http_status'],
            'wire_sha256': native['wire_sha256'],
        }
        if inline:
            receipt['mode'] = 'inline_stream'
        digest = write_once(directory / 'response_acceptance.json', receipt)
        native.update(response_id=initial['id'], acceptance_sha256=digest)
        self._state(attempt, 'request_started', phase='inline_accepted' if inline else 'background_accepted',
                    **{key: value for key, value in native.items() if key != 'state'})

    def _send(self, attempt, body, native, directory):
        headers = {'Content-Type': 'application/json', 'X-Client-Request-Id': attempt}
        if self.settings.inline_stream:
            return self._send_inline(attempt, body, native, directory, headers)
        if not self.settings.background:
            return self.http.post(self.endpoint, content=body, headers=headers)

        deadline = time.monotonic() + self.timeout
        headers['Accept'] = 'text/event-stream'

        def record(event):
            append(directory / 'response_retrieval.jsonl', {
                'time': time.time(), 'response_id': native['response_id'], **event,
            })

        try:
            with self.http.stream('POST', self.endpoint, content=body, headers=headers,
                                  timeout=min(60, self.timeout), follow_redirects=False) as response:
                native.update(http_status=response.status_code, request_id=response.headers.get('x-request-id'))
                if not response.is_success:
                    response.read()
                    return response
                created = read_created_response(response.iter_lines(), deadline)
                if created is None:
                    raise ResponsesFailure('The POST stream ended before recording a response ID')
                self._accept_stream(attempt, created, native, directory)
        except httpx.TransportError as error:
            if 'acceptance_sha256' not in native:
                raise
            record({'state': 'acceptance_stream_error', 'error_type': type(error).__name__})

        response = retrieve_response(self.http, self.endpoint, native['response_id'],
                                     deadline=deadline, record=record)
        native.update(readback_http_status=response.status_code, readback_request_id=response.headers.get('x-request-id'))
        return response

    def _send_inline(self, attempt, body, native, directory, headers):
        deadline = time.monotonic() + self.timeout
        headers['Accept'] = 'text/event-stream'

        def accept(initial):
            self._accept_stream(attempt, initial, native, directory, inline=True)

        with self.http.stream('POST', self.endpoint, content=body, headers=headers,
                              follow_redirects=False) as response:
            native.update(http_status=response.status_code, request_id=response.headers.get('x-request-id'))
            if not response.is_success:
                response.read()
                return response
            if not response.headers.get('content-type', '').lower().startswith('text/event-stream'):
                raise ResponsesFailure('Inline Responses returned no event stream')
            value, event, event_sha256 = read_inline_response(response.iter_lines(), deadline, accept)
            encoded = _encode_wire(value)
            native['stream_terminal_sha256'] = write_once(directory / 'response_stream_terminal.json', {
                'attempt_id': attempt, 'session_id': self.session_id, 'response_id': native['response_id'],
                'wire_sha256': native['wire_sha256'], 'acceptance_sha256': native['acceptance_sha256'],
                'event': event, 'event_sha256': event_sha256,
                'response_sha256': hashlib.sha256(encoded).hexdigest(),
            })
            return httpx.Response(response.status_code, content=encoded)

    def complete(self, messages, tools):
        if self._failed:
            raise ResponsesFailure('The previous API request was unresolved or rejected')
        if self.budget.view()['remaining'] == 0:
            raise BudgetExhausted('Assigned model allowance exhausted; no request sent')
        pause = (self.root.parent if self.role == 'manager' else self.root) / 'PAUSE'
        while pause.exists():
            time.sleep(0.25)
        attempt = uuid.uuid4().hex
        self.last_attempt_id, self.last_delivery = attempt, None
        directory = self.root / 'api' / attempt
        directory.mkdir(parents=True, mode=0o700)
        request, body, wire_sha, manifest = self._prepare(messages, tools, directory)
        # Any failure after allowance reservation blocks further sends on this
        # chain, including a local write failure after the provider replied.
        self._failed = True
        self.budget.reserve(attempt, self.role)
        started = time.monotonic()
        native = {'state': 'outcome_unknown', 'previous_response_id': self._previous_response_id,
                  'wire_sha256': wire_sha}
        self._state(attempt, 'request_started', previous_response_id=self._previous_response_id,
                    wire_sha256=wire_sha)
        try:
            response = self._send(attempt, body, native, directory)
            data = self._read(response, native, directory)
            tool, arguments = _visible_tool(data, request.tool_names)
            reply = {'id': native['response_id'], 'model': self.model, 'choices': [{
                'message': {'role': 'assistant', 'content': None, 'tool_calls': [{
                    'type': 'function', 'id': attempt, 'function': {'name': tool, 'arguments': arguments},
                }]}, 'finish_reason': 'tool_calls',
            }], 'usage': native['usage'] or {}}
            delivery = self._delivery(attempt, native, manifest, request)
            native['host_reply_sha256'] = write_once(directory / 'visible_response.json', reply)
            native['delivery_sha256'] = write_once(directory / 'delivery.json', delivery)
            native['state'] = 'provider_complete'
        except BaseException as error:
            native['error_type'] = type(error).__name__
            if isinstance(error, (httpx.HTTPError, ValueError, TypeError, KeyError, TimeoutError)):
                raise ResponsesFailure('API reply could not be verified. No host tool accepted.') from None
            raise
        finally:
            native['wall_seconds'] = time.monotonic() - started
            metadata_sha = write_once(directory / 'response_metadata.json', native)
            self._state(attempt, **native)
        write_once(directory / 'host_reply_committed.json', {
            'attempt_id': attempt, 'response_id': native['response_id'],
            'metadata_sha256': metadata_sha, 'delivery_sha256': native['delivery_sha256'],
            'host_reply_sha256': native['host_reply_sha256'],
        })
        self._state(attempt, **{**native, 'state': 'turn_complete'})
        self._messages = messages
        self._submitted = len(messages)
        self._host_prefix = tuple(messages)
        self._previous_response_id = native['response_id']
        self._previous_attempt = attempt
        self._returned_ids.add(self._previous_response_id)
        # The provider's explicit compaction item invalidates the retained
        # question link. Future attribution requires another full delivery.
        self._decision_question_input = (
            request.question_input if 'compaction' not in native['output_types'] else None
        )
        if request.new_question:
            self._seen_question_ids.add(request.new_question['id'])
        self.last_delivery = delivery
        self._failed = False
        return reply

    def summary(self):
        return summarize_api_role(self.root, role=self.role, model=self.model, effort=self.effort)
