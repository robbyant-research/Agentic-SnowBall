"""API transports that send the complete public dialogue on each request."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import time
import uuid

import httpx

from ..budget import BudgetExhausted
from ..information import model_messages
from ..trace import append, write_once
from .chat_stream import read_inline_chat
from .delivery import native_delivery
from .history_formats import HISTORY_FORMATS, history_ledger, history_submission
from .inputs import archive_input
from .request import prepare_request
from .structured_reply import HistoryTransportFailure


class ExplicitHistoryClient:
    """One owned dialogue per episode or manager transaction."""

    def __init__(self, root, *, settings, role, budget, api_key=None, timeout=600, http=None):
        self.root = Path(root)
        self.role, self.budget = role, budget
        self.backend = settings.backend
        self.wire = HISTORY_FORMATS[self.backend]
        if settings.inline_stream and self.backend != 'chat_completions':
            raise ValueError('This explicit-history backend does not support streaming')
        if settings.native_tool_calls and self.backend != 'chat_completions':
            raise ValueError('Native function calling requires Chat Completions')
        self.native_tool_calls = settings.native_tool_calls
        if settings.prune_old_images_to_fit and (
                self.backend != 'chat_completions' or type(settings.max_request_bytes) is not int
                or settings.max_request_bytes < 1):
            raise ValueError('Pruning old images requires Chat Completions and a positive byte limit')
        compact_json = settings.compact_host_json_to_fit
        if type(compact_json) is not bool or (compact_json and (
                self.backend != 'chat_completions' or type(settings.max_request_bytes) is not int
                or settings.max_request_bytes < 1)):
            raise ValueError('Host JSON compaction requires Chat Completions and a positive byte limit')
        self.evidence_max_images = settings.evidence_max_images
        if (type(self.evidence_max_images) is not int or not 0 <= self.evidence_max_images <= 6
                or (self.evidence_max_images != 6 and (role != 'manager' or self.backend != 'chat_completions'))):
            raise ValueError('Only a Chat manager may select a smaller evidence image allowance')
        self.timeout = timeout
        self.model, self.effort = settings.model, settings.effort
        self.endpoint = settings.base_url + self.wire.PATH
        self.ledger = self.root / history_ledger(self.wire)
        contract = self.root / (self.wire.ARCHIVE + '_role_contract.json')
        known_ledgers = [history_ledger(wire) for wire in HISTORY_FORMATS.values()]
        known_ledgers.extend(('api_calls.jsonl', 'responses_calls.jsonl', 'cli_calls.jsonl'))
        if (contract.exists() or budget.view()['used']
                or any((self.root / name).exists() for name in known_ledgers)):
            raise HistoryTransportFailure('An existing role requires reconciliation')
        if http is None and not api_key:
            raise ValueError('An API credential is required')
        self._contract = {'transport': self.backend, 'endpoint': self.endpoint,
                          'protocol_headers': self.wire.HEADERS, 'role': role,
                          'model': self.model, 'reported_model': settings.reported_model or self.model,
                          'effort': self.effort, 'max_request_bytes': settings.max_request_bytes,
                          'max_request_images': settings.max_request_images,
                          'max_output_tokens': settings.max_output_tokens, 'allowance': budget.view()['limit']}
        if settings.inline_stream:
            self._contract['inline_stream'] = True
        if settings.native_tool_calls:
            self._contract['native_tool_calls'] = True
        if settings.reported_model_aliases:
            if self.backend != 'chat_completions':
                raise ValueError('Only Chat Completions supports configured response model aliases')
            self._contract['reported_model_aliases'] = list(settings.reported_model_aliases)
        if settings.prune_old_images_to_fit:
            self._contract['prune_old_images_to_fit'] = True
        if compact_json:
            self._contract['compact_host_json_to_fit'] = True
        if self.evidence_max_images != 6:
            self._contract['evidence_max_images'] = self.evidence_max_images
        try:
            self._contract_hash = write_once(contract, self._contract)
        except FileExistsError:
            raise HistoryTransportFailure('Another client owns this model role') from None
        self._owns_http = http is None
        self.http = http if http is not None else httpx.Client(
            headers=self.wire.authentication(api_key), timeout=httpx.Timeout(timeout, connect=20),
            follow_redirects=False, trust_env=False,
        )
        self.workspace = self.root/f'{role}_workspace'
        (self.workspace/'images').mkdir(parents=True, exist_ok=True, mode=0o700)
        self.knowledge_provider = None
        self.operator_contract = None
        self._automatic_repeat = None
        self._automatic_statement_input = None
        self._failed = False
        self._returned_ids = set()
        self._reset()

    def close(self):
        if self._owns_http:
            self.http.close()

    def _reset(self):
        self.session_id = uuid.uuid4().hex
        self.last_attempt_id = self.last_delivery = None
        self._messages = None
        self._host_prefix = ()
        self._submitted = 0
        self._host_system = ''
        self._history = []
        self._image_count = 0
        self._image_cutoff = None
        self._previous_attempt = None
        self._decision_question_input = None
        self._seen_questions = set()

    def start_transaction(self):
        if self.role != 'manager' or self._failed:
            raise HistoryTransportFailure('A new transaction requires a healthy manager')
        self._reset()

    def _state(self, attempt, state, **fields):
        append(self.ledger, {'attempt_id': attempt, 'state': state, 'role': self.role,
            'model': self.model, 'session_id': self.session_id, 'time': time.time(), **fields})

    def _prepare(self, messages, tools, directory):
        if self._messages is not None and messages is not self._messages:
            raise HistoryTransportFailure('The original host conversation must own this dialogue')
        if len(messages) < self._submitted or any(
                before is not after for before, after in zip(self._host_prefix, messages)):
            raise HistoryTransportFailure('The submitted host conversation prefix changed')
        tail = messages[self._submitted:]
        receipts = [message.get('tool_call_id') for message in tail if message.get('role') == 'tool']
        if receipts != ([self._previous_attempt] if self._previous_attempt else []):
            raise HistoryTransportFailure('The host result must match the last accepted tool')
        messages[self._submitted:] = model_messages(tail)
        inputs = directory/'input'
        inputs.mkdir()
        archived, images = archive_input(messages, inputs, start=self._submitted, role=self.role,
            workspace=self.workspace, session_id=self.session_id, failure=HistoryTransportFailure)
        request = prepare_request(
            self, messages, tools, archived, images, inputs,
            native_tool_calls=self._contract.get('native_tool_calls', False),
        )
        schema = json.loads((inputs/'schema.json').read_bytes())
        submission = history_submission(
            self.wire, self._contract, request.instructions, schema, request.prompt, images,
            self._history, self._image_count, self._image_cutoff,
        )
        image_limit = self._contract['max_request_images']
        if image_limit is not None and submission.image_count > image_limit:
            raise HistoryTransportFailure('The complete dialogue exceeds the configured image allowance')
        wire = sha256(submission.body).hexdigest()
        manifest = (inputs/'image_manifest.json').read_bytes()
        context_window = {'image_history_cutoff': submission.image_cutoff} if submission.image_cutoff is not None else {}
        if submission.host_json_compaction is not None:
            context_window['host_json_compaction'] = submission.host_json_compaction
        write_once(directory/'invocation.json', {'role_contract_sha256': self._contract_hash,
            'session_id': self.session_id, 'previous_host_attempt': self._previous_attempt,
            'request_sha256': wire, 'prompt_sha256': request.prompt_sha256,
            'instructions_sha256': sha256(request.instructions.encode()).hexdigest(),
            'schema_sha256': sha256((inputs/'schema.json').read_bytes()).hexdigest(),
            'image_manifest_sha256': sha256(manifest).hexdigest(), 'image_sha256s': [path.stem for path in images],
            'body_bytes': len(submission.body), 'submitted_images': submission.image_count,
            **context_window})
        byte_limit = self._contract['max_request_bytes']
        if byte_limit is not None and len(submission.body) > byte_limit:
            raise HistoryTransportFailure('The complete dialogue exceeds the configured body limit')
        return request, submission, wire, manifest

    def _receive(self, response, directory, native):
        request_id = next((response.headers[name] for name in self.wire.REQUEST_ID_HEADERS
                           if name in response.headers), None)
        native.update(http_status=response.status_code, request_id=request_id,
                      provider_response_sha256=sha256(response.content).hexdigest())
        payload = response.json()
        if not response.is_success:
            reason = self.wire.explicit_failure(response.status_code, payload) if isinstance(payload, dict) else None
            if reason:
                native.update(state='turn_failed', provider_error={'type': reason})
            raise HistoryTransportFailure(f'Model API HTTP {response.status_code}')
        return self._accept_reply(payload, directory, native)

    def _accept_reply(self, payload, directory, native):
        candidate_id = payload.get('id') if isinstance(payload, dict) else None
        if self.wire.valid_response_id(candidate_id):
            native.update(response_id=candidate_id, state='turn_rejected')
        usage = self.wire.reported_usage(payload.get('usage')) if isinstance(payload, dict) else None
        native['usage'] = usage
        public = self.wire.public_reply(payload)
        native['public_response_sha256'] = write_once(directory/'provider_public_response.json', public)
        native['reported_model'] = public['model']
        native['output_types'] = self.wire.output_types(public)
        if native.get('response_id') in self._returned_ids:
            raise HistoryTransportFailure('Duplicate provider response ID')
        return public

    def _request(self, attempt, body, directory, native, started):
        headers = {'Content-Type': 'application/json', **self.wire.HEADERS, 'X-Client-Request-Id': attempt}
        if not self._contract.get('inline_stream'):
            response = self.http.post(self.endpoint, content=body, follow_redirects=False, headers=headers)
            return self._receive(response, directory, native)
        headers['Accept'] = 'text/event-stream'
        deadline = started + self.timeout if self.timeout is not None else float('inf')
        diagnostics = native['stream_diagnostics'] = {'stage': 'http_headers'}
        with self.http.stream('POST', self.endpoint, content=body, follow_redirects=False, headers=headers) as response:
            request_id = next((response.headers[name] for name in self.wire.REQUEST_ID_HEADERS
                               if name in response.headers), None)
            native.update(http_status=response.status_code, request_id=request_id)
            if not response.is_success:
                diagnostics['stage'] = 'http_error_body'
                response.read()
                return self._receive(response, directory, native)
            diagnostics['stage'] = 'media_type'
            media_type = response.headers.get('content-type', '').partition(';')[0].strip().lower()
            if media_type != 'text/event-stream':
                raise HistoryTransportFailure('Expected a Chat completion stream')

            def accept(response_id, initial_digest):
                identity = {
                    'attempt_id': attempt, 'response_id': response_id, 'request_id': request_id,
                    'model': self._contract['reported_model'], 'wire_sha256': native['wire_sha256'],
                    'initial_data_sha256': initial_digest,
                }
                digest = write_once(directory/'provider_acceptance.json', identity)
                native.update(accepted_response_id=response_id, acceptance_sha256=digest)
                self._state(attempt, 'response_accepted', **{k: v for k, v in native.items() if k != 'state'})

            payload, digest = read_inline_chat(
                response.iter_lines(), model=self._contract['reported_model'], deadline=deadline, accept=accept,
                diagnostics=diagnostics,
                aliases=self._contract.get('reported_model_aliases', ()),
                native_tool_calls=self._contract.get('native_tool_calls', False),
            )
        native.update(provider_response_sha256=digest, provider_response_digest_scope='sse_data_until_done')
        diagnostics['stage'] = 'public_reply'
        return self._accept_reply(payload, directory, native)

    def complete(self, messages, tools):
        if self._failed:
            raise HistoryTransportFailure('The previous API request requires reconciliation')
        if not self.budget.view()['remaining']:
            raise BudgetExhausted('Assigned model allowance exhausted; no request sent')
        pause = (self.root.parent if self.role == 'manager' else self.root)/'PAUSE'
        while pause.exists():
            time.sleep(.25)
        attempt = uuid.uuid4().hex
        self.last_attempt_id, self.last_delivery = attempt, None
        directory = self.root / self.wire.ARCHIVE / attempt
        directory.mkdir(parents=True, mode=0o700)
        request, submission, wire, manifest = self._prepare(messages, tools, directory)
        body = submission.body
        self._failed = True
        self.budget.reserve(attempt, self.role)
        started = time.monotonic()
        native = {'state': 'outcome_unknown', 'wire_sha256': wire, 'body_bytes': len(body)}
        self._state(attempt, 'request_started', wire_sha256=wire, body_bytes=len(body))
        try:
            public = self._request(attempt, body, directory, native, started)
            diagnostics = native.get('stream_diagnostics')
            if diagnostics is not None:
                diagnostics['stage'] = 'host_tool_validation'
            reply, assistant = self.wire.host_reply(public, self._contract, request.tool_names, attempt, native['usage'])
            if diagnostics is not None:
                diagnostics['stage'] = 'host_tool_validated'
            delivery = native_delivery(attempt, self.session_id, native, manifest, request,
                self._seen_questions, view_scope='new_host_images_in_explicit_public_history')
            if submission.image_cutoff is not None:
                delivery['image_history_cutoff'] = submission.image_cutoff
            if submission.host_json_compaction is not None:
                delivery['host_json_compaction'] = submission.host_json_compaction
            native['host_reply_sha256'] = write_once(directory/'visible_response.json', reply)
            native['delivery_sha256'] = write_once(directory/'delivery.json', delivery)
            native['state'] = 'provider_complete'
        except BaseException as error:
            native['error_type'] = type(error).__name__
            if isinstance(error, (httpx.HTTPError, TimeoutError, ValueError, TypeError, KeyError)):
                raise HistoryTransportFailure('API reply could not be verified. No host tool accepted.') from None
            raise
        finally:
            native['wall_seconds'] = time.monotonic() - started
            meta = write_once(directory/'response_metadata.json', native)
            self._state(attempt, **native)
        write_once(directory/'host_reply_committed.json', {'attempt_id': attempt,
            'response_id': native['response_id'], 'metadata_sha256': meta,
            'host_reply_sha256': native['host_reply_sha256'], 'delivery_sha256': native['delivery_sha256']})
        self._state(attempt, **{**native, 'state': 'turn_complete'})
        self._remember_committed_reply(messages, request, submission, delivery, assistant)
        self._failed = False
        return reply

    def _remember_committed_reply(self, messages, request, submission, delivery, assistant):
        """Advance the local dialogue after the immutable host reply is committed."""
        self._history = submission.history
        self._history.extend((submission.user, assistant))
        self._image_count = submission.image_count
        self._image_cutoff = submission.image_cutoff
        self._messages, self._host_prefix, self._submitted = messages, tuple(messages), len(messages)
        self._previous_attempt = delivery['native_attempt_id']
        self._returned_ids.add(delivery['provider_response_id'])
        self._decision_question_input = request.question_input
        if request.new_question:
            self._seen_questions.add(request.new_question['id'])
        self.last_delivery = delivery

    def summary(self):
        from .history_archive import summarize_history_role

        return summarize_history_role(self.root, self.backend, self.role, self.model, self.effort, self.budget.view()['used'])
