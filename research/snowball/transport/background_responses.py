"""Background Responses transport and server-side queue recovery."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
import uuid
from datetime import date
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from ..native_usage import add_usage, token_values
from ..trace import append, write_once
from .background_context import HostModelContext
from .response_readback import PENDING_STATUSES, TERMINAL_STATUSES, read_created_response


TRANSPORT = 'openai_responses'
ENDPOINT = 'https://api.openai.com/v1/responses'


def credential_available():
    return any(os.environ.get(key) for key in ('OPENAI_API_KEY', 'OPENAI_API_KEY_FILE', 'SNOWBALL_OPENAI_KEY_FILE'))


class ResponsesFailure(RuntimeError):
    pass


class BackgroundResponseTimeout(ResponsesFailure):
    pass


class ConfirmedQueueCancellation(ResponsesFailure):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def normalized_usage(value):
    """Keep the provider's parent counters and subsets separate."""
    detail_in = value['input_tokens_details']
    detail_out = value['output_tokens_details']
    return token_values({
        'input_tokens': value['input_tokens'],
        'cached_input_tokens': detail_in.get('cached_tokens', 0),
        'cache_write_input_tokens': detail_in.get('cache_write_tokens', 0),
        'output_tokens': value['output_tokens'],
        'reasoning_output_tokens': detail_out.get('reasoning_tokens', 0),
        'total_tokens': value['total_tokens'],
    })


class ResponsesClient(HostModelContext):
    failure = ResponsesFailure

    def __init__(self, root: Path, *, role='policy', budget=None, timeout=600,
                 service_tier=None, settings, hold_paths=()):
        self._initialize_context(root, role, budget)
        self.model = settings['model']
        self.effort = settings['effort']
        self.compact_threshold = settings['compact_threshold']
        self.max_output_tokens = settings['max_output_tokens']
        self.queue_recovery_seconds = settings.get('queue_recovery_seconds')
        if self.queue_recovery_seconds is not None and (
            type(self.queue_recovery_seconds) is not int or self.queue_recovery_seconds < 60
        ):
            raise ValueError('Explicit queue recovery requires at least 60 seconds')
        self._can_replace_queued_response = False
        episode = self.root.parent if self.role == 'manager' else self.root
        self._hold_paths = (*hold_paths, episode / 'PAUSE', episode / 'STOP')
        self.timeout = timeout
        self.service_tier = service_tier or 'default'
        if self.service_tier != 'default':
            raise ValueError('Responses transport currently supports Standard service')
        if not credential_available():
            raise ResponsesFailure('Set OPENAI_API_KEY or SNOWBALL_OPENAI_KEY_FILE for the Responses transport')
        self._opener = build_opener(NoRedirect())
        self._previous_response_id = None
        self._window = 0
        self._question = None

    def start_transaction(self):
        if self.role != 'manager':
            raise ValueError('The policy response chain is episode-scoped')
        if self._failed:
            raise ResponsesFailure('The previous Responses request is unresolved')
        self.session_id = None
        self._previous_response_id = None
        self._messages_ref = None
        self._submitted = 0
        self._host_system = ''
        self._window = 0
        self._question = None
        self.last_delivery = None

    def set_automatic_repeat(self, proposal):
        # A later server compaction may remove the earlier exact statement.
        # Keep delivering the full, freshly qualified answer.
        return None

    @staticmethod
    def _created_response(stream, deadline):
        response = read_created_response(stream, deadline)
        if response is not None:
            return response
        raise ResponsesFailure('The Responses stream ended without a valid response.created identity')

    def _post(self, body, attempt, api_key):
        deadline = time.monotonic() + self.timeout
        directory = self.root / 'responses' / attempt
        request = Request(ENDPOINT, data=body, headers={
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json',
            'Accept': 'text/event-stream',
            'X-Client-Request-Id': attempt,
        }, method='POST')
        with self._opener.open(request, timeout=min(60, self.timeout)) as stream:
            request_id = stream.headers.get('x-request-id')
            write_once(directory / 'response_headers.json', {'request_id': request_id})
            response = self._created_response(stream, deadline)
            response_id = response['id']
            write_once(directory / 'response_acceptance.json', {
                'response_id': response_id, 'request_id': request_id, 'status': response.get('status'),
            })
            if response.get('status') != 'queued':
                self._can_replace_queued_response = False
        return self._poll_response(response_id, request_id, attempt, api_key, deadline), request_id

    def _poll_response(self, response_id, request_id, attempt, api_key, deadline):
        identity = {'response_id': response_id, 'request_id': request_id}
        self._record(attempt, 'request_started', phase='background_accepted', **identity)
        request = Request(f'{ENDPOINT}/{response_id}', headers={'Authorization': f'Bearer {api_key}'})
        delay = 2.0
        started = time.monotonic()
        slow_poll_after = started + 90
        still_queued = True
        while time.monotonic() < deadline:
            time.sleep(min(delay, max(0, deadline - time.monotonic())))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            self._record(attempt, 'request_started', phase='retrieval_started', **identity)
            retrieval_request_id = None
            try:
                with self._opener.open(request, timeout=min(20, remaining)) as stream:
                    retrieval_request_id = stream.headers.get('x-request-id')
                    result = json.load(stream)
            except HTTPError as error:
                with error:
                    self._record(attempt, 'request_started', phase='retrieval_error', **identity,
                                 retrieval_http_status=error.code,
                                 retrieval_request_id=error.headers.get('x-request-id'))
                if error.code not in (404, 408, 429) and not 500 <= error.code < 600:
                    raise ResponsesFailure('The accepted response could not be retrieved') from None
            except (URLError, OSError, HTTPException, ValueError) as error:
                self._record(attempt, 'request_started', phase='retrieval_error', **identity,
                             retrieval_request_id=retrieval_request_id, error_type=type(error).__name__)
            else:
                if not isinstance(result, dict) or result.get('id') != response_id:
                    raise ResponsesFailure('The retrieved response did not match the accepted ID')
                status = result.get('status')
                self._record(attempt, 'request_started', phase='retrieval_received', **identity,
                             retrieval_request_id=retrieval_request_id, status=status)
                if status in TERMINAL_STATUSES:
                    return result
                if status not in PENDING_STATUSES:
                    raise ResponsesFailure('The accepted response has an unrecognized status')
                still_queued = still_queued and status == 'queued'
                if (still_queued and self._can_replace_queued_response
                        and time.monotonic() - started >= self.queue_recovery_seconds
                        and not any(path.exists() for path in self._hold_paths)):
                    self._can_replace_queued_response = False
                    terminal = self._cancel_queued_response(attempt, request, identity, deadline)
                    if terminal is not None:
                        return terminal
            delay = min(delay * 1.5, 15 if time.monotonic() >= slow_poll_after else 6)
        raise BackgroundResponseTimeout('The accepted response did not reach a terminal state before the deadline')

    def _cancel_queued_response(self, attempt, retrieval, identity, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        cancel = Request(retrieval.full_url + '/cancel', method='POST',
                         headers=dict(retrieval.header_items()))
        self._record(attempt, 'request_started', phase='queue_cancellation_started', **identity)
        try:
            with self._opener.open(cancel, timeout=min(20, remaining)) as stream:
                result = json.load(stream)
                cancel_request_id = stream.headers.get('x-request-id')
        except (URLError, OSError, HTTPException, ValueError) as error:
            if isinstance(error, HTTPError):
                error.close()
            self._record(attempt, 'request_started', phase='queue_cancellation_unconfirmed',
                         **identity, error_type=type(error).__name__)
            return None
        if (not isinstance(result, dict) or result.get('id') != identity['response_id']
                or result.get('status') not in TERMINAL_STATUSES):
            self._record(attempt, 'request_started', phase='queue_cancellation_unconfirmed', **identity)
            return None
        evidence = {**identity, 'status': result['status'], 'cancel_request_id': cancel_request_id}
        write_once(self.root / 'responses' / attempt / 'queue_cancellation.json', evidence)
        self._record(attempt, 'request_started', phase='queue_cancellation_confirmed', **evidence)
        return result

    def _record(self, attempt, state, **details):
        append(self.root / 'responses_calls.jsonl', {
            'attempt_id': attempt, 'state': state, 'role': self.role,
            'thread_id': self.session_id, 'model': self.model, 'effort': self.effort,
            'time': time.time(), **details,
        })

    @staticmethod
    def _read_tool(body):
        if body.get('status') != 'completed' or body.get('error'):
            raise ResponsesFailure('The API did not complete a usable response')
        text = []
        for item in body['output']:
            if item['type'] in ('reasoning', 'compaction'):
                continue
            if (item['type'] != 'message' or item.get('role') != 'assistant'
                    or item.get('status') != 'completed'):
                raise ResponsesFailure('The API returned an unexpected output item')
            for part in item['content']:
                if part['type'] != 'output_text':
                    raise ResponsesFailure('The API returned a refusal or non-text output')
                text.append(part['text'])
        if len(text) != 1:
            raise ResponsesFailure('The API must return exactly one structured tool choice')
        result = json.loads(text[0])
        if (not isinstance(result, dict) or set(result) != {'tool', 'arguments_json'}
                or any(not isinstance(value, str) for value in result.values())):
            raise ResponsesFailure('The API returned an invalid tool choice envelope')
        return result

    def _delivery(self, request, prompt_hash, request_hash, views, manifest_hash,
                  attempt, response_id, previous_response_id, compacted):
        first_question = None
        if self.role == 'policy':
            for message in request.payload['conversation']:
                content = message.get('content')
                if message.get('role') != 'tool' or not isinstance(content, str):
                    continue
                if '"decision_question"' not in content:
                    continue
                try:
                    packet = json.loads(content)
                except ValueError:
                    continue
                question = packet.get('decision_question') if isinstance(packet, dict) else None
                if isinstance(question, dict) and isinstance(question.get('id'), str):
                    first_question = {'id': question['id'], 'sha256': prompt_hash}
        if compacted:
            self._window += 1
            # The API does not expose the exact contents of the compacted prefix.
            self._question = None
        if first_question is not None and not compacted:
            self._question = first_question
        automatic = request.payload.get('current_readout', {}).get('automatic_experience')
        delivery = {
            'native_attempt_id': attempt, 'native_session_id': self.session_id,
            'transport': TRANSPORT, 'response_id': response_id,
            'previous_response_id': previous_response_id, 'request_sha256': request_hash,
            'input_sha256': prompt_hash, 'manifest_sha256': manifest_hash, 'views': views,
            'automatic_experience_sha256': (
                hashlib.sha256(json.dumps(automatic, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
                if automatic is not None else None
            ),
            'decision_question_retained': self._question is not None,
            'decision_question_retention_source': 'completed_responses_chain_without_compaction_in_window',
            'automatic_context_window': self._window,
        }
        if first_question is not None:
            delivery['decision_question_input'] = first_question
        navigation = (request.preparation or {}).get('decision_question')
        if navigation:
            delivery['decision_question_navigation'] = navigation['id']
        return delivery

    def complete(self, messages, tools):
        try:
            return self._complete_once(messages, tools, allow_replacement=True)
        except ConfirmedQueueCancellation:
            if any(path.exists() for path in self._hold_paths):
                self._failed = True
                raise
            try:
                return self._complete_once(messages, tools, allow_replacement=False)
            except BaseException:
                self._failed = True
                raise

    def _complete_once(self, messages, tools, *, allow_replacement):
        from ..budget import BudgetExhausted

        if self._failed:
            raise ResponsesFailure('The previous Responses request is unresolved')
        remaining_budget = self.budget.view()['remaining'] if self.budget is not None else None
        if remaining_budget == 0:
            raise BudgetExhausted('Assigned model allowance exhausted; no request sent')
        self._can_replace_queued_response = (
            allow_replacement and self.queue_recovery_seconds is not None
            and remaining_budget is not None and remaining_budget >= 2
        )
        if self._previous_response_id and messages is not self._messages_ref:
            raise ResponsesFailure('Response chain does not match the host conversation')

        pause = (self.root.parent if self.role == 'manager' else self.root) / 'PAUSE'
        while pause.exists():
            time.sleep(.25)
        self._project(messages)
        self.last_delivery = None
        attempt = uuid.uuid4().hex
        self.last_attempt_id = attempt
        if self.session_id is None:
            self.session_id = uuid.uuid4().hex
        directory = self.root / 'responses' / attempt
        inputs = directory / 'input'
        directory.mkdir(parents=True, mode=0o700)
        inputs.mkdir()
        request = self._request_material(messages, tools, inputs)
        if self.budget is not None:
            request.payload['call_budget']['scope'] = 'Durably reserved Responses POST requests'
        prompt = json.dumps(request.payload, ensure_ascii=False)
        prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
        (inputs / 'prompt.txt').write_text(prompt)
        self._write_input_metrics(request, messages, inputs, prompt)
        manifest = (inputs / 'image_manifest.json').read_bytes()
        manifest_hash = hashlib.sha256(manifest).hexdigest()
        views = [{key: value for key, value in row.items() if key != 'path'}
                 for row in json.loads(manifest)]
        parts = [{'type': 'input_text', 'text': prompt}]
        for attachment, path in enumerate(request.images, 1):
            image = path.read_bytes()
            if hashlib.sha256(image).hexdigest() != path.stem:
                raise ResponsesFailure('The image changed before API submission')
            parts.extend([
                {'type': 'input_text', 'text': f'RGB attachment {attachment}'},
                {'type': 'input_image', 'detail': 'original',
                 'image_url': 'data:image/jpeg;base64,' + base64.b64encode(image).decode('ascii')},
            ])
        parent = self._previous_response_id
        body = {
            'model': self.model, 'reasoning': {'effort': self.effort},
            'service_tier': self.service_tier, 'instructions': request.instructions,
            'input': [{'role': 'user', 'content': parts}],
            'text': {'format': {'type': 'json_schema', 'name': 'host_tool_choice',
                                'schema': request.schema, 'strict': True}},
            'store': True, 'background': True, 'stream': True, 'truncation': 'disabled',
            'max_output_tokens': self.max_output_tokens,
            'context_management': [{'type': 'compaction', 'compact_threshold': self.compact_threshold}],
        }
        if parent:
            body['previous_response_id'] = parent
        wire = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        request_hash = hashlib.sha256(wire).hexdigest()
        write_once(directory / 'request.json', {
            'endpoint': ENDPOINT, 'method': 'POST', 'model': self.model, 'effort': self.effort,
            'service_tier': self.service_tier, 'session_id': self.session_id,
            'previous_response_id': parent, 'attempt_id': attempt, 'request_sha256': request_hash,
            'input_sha256': prompt_hash, 'manifest_sha256': manifest_hash, 'image_count': len(request.images),
            'compact_threshold': self.compact_threshold, 'max_output_tokens': self.max_output_tokens,
            'body_bytes': len(wire), 'store': True, 'background': True, 'stream': True,
        })
        while pause.exists():
            time.sleep(.25)
        key_file = os.environ.get('OPENAI_API_KEY_FILE') or os.environ.get('SNOWBALL_OPENAI_KEY_FILE')
        api_key = os.environ.get('OPENAI_API_KEY') or (Path(key_file).read_text().strip() if key_file else '')
        if not api_key:
            raise ResponsesFailure('The Responses credential is unavailable')
        if self.budget is not None:
            self.budget.reserve(attempt, self.role)
        self._record(attempt, 'request_started', request_sha256=request_hash)
        started = time.monotonic()
        metadata = {}
        known = False
        try:
            result, request_id = self._post(wire, attempt, api_key)
            if not isinstance(result, dict) or not isinstance(result.get('id'), str):
                raise ResponsesFailure('The API response identity is missing')
            response_id = result['id']
            status = result.get('status')
            known = status in TERMINAL_STATUSES
            compacted = sum(item.get('type') == 'compaction' for item in result.get('output') or ())
            metadata = {
                'response_id': response_id, 'request_id': request_id, 'status': status,
                'response_model': result.get('model'), 'response_service_tier': result.get('service_tier'),
                'previous_response_id': result.get('previous_response_id'), 'compactions': compacted,
                'response_effort': (result.get('reasoning') or {}).get('effort'),
                'incomplete_reason': (result.get('incomplete_details') or {}).get('reason'),
            }
            try:
                usage = normalized_usage(result['usage'])
            except (KeyError, TypeError, AttributeError, ValueError):
                metadata['usage_issue'] = 'missing_or_invalid_usage'
            else:
                metadata['usage'] = usage
            write_once(directory / 'response_metadata.json', metadata)
            if status == 'cancelled' and (directory / 'queue_cancellation.json').is_file():
                raise ConfirmedQueueCancellation('The original queued response was cancelled')
            if (response_id == parent or metadata['previous_response_id'] != parent
                    or not self._matches_model(metadata['response_model'])
                    or metadata['response_effort'] != self.effort
                    or metadata['response_service_tier'] != self.service_tier):
                raise ResponsesFailure('The API returned a different model, effort, tier or response chain')
            if 'usage' not in metadata:
                raise ResponsesFailure('The API response usage did not reconcile')
            fitted = self._read_tool(result)
            names = request.schema['properties']['tool']['enum']
            response = self._tool_response(fitted, names, attempt, response_id, usage)
            write_once(directory / 'visible_response.json', response)
            delivery = self._delivery(request, prompt_hash, request_hash, views, manifest_hash,
                                      attempt, response_id, parent, compacted)
            write_once(directory / 'delivery.json', delivery)
            self._record(attempt, 'turn_complete', **metadata, wall_seconds=time.monotonic() - started)
        except BaseException as error:
            self._failed = not isinstance(error, ConfirmedQueueCancellation)
            for filename in ('response_headers.json', 'response_acceptance.json'):
                evidence = directory / filename
                if evidence.is_file():
                    for name, value in json.loads(evidence.read_text()).items():
                        metadata.setdefault(name, value)
            if isinstance(error, HTTPError):
                try:
                    failure = json.loads(error.read(65536)).get('error', {})
                    code = failure.get('code')
                    if isinstance(code, str) and code.replace('_', '').isalnum() and len(code) < 65:
                        metadata['api_error_code'] = code
                except (OSError, HTTPException, AttributeError, ValueError):
                    pass
                finally:
                    error.close()
                metadata.update(http_status=error.code, request_id=error.headers.get('x-request-id'))
                known = 400 <= error.code < 500 and error.code != 408
            self._record(attempt, 'turn_rejected' if known else 'outcome_unknown', **metadata,
                         error_type=type(error).__name__, wall_seconds=time.monotonic() - started)
            if isinstance(error, (KeyboardInterrupt, SystemExit, ResponsesFailure)):
                raise
            raise ResponsesFailure('Responses request failed; see the attempt ledger') from None
        self._previous_response_id = response_id
        self._messages_ref = messages
        self._submitted = len(messages)
        self.last_delivery = delivery
        return response

    def _matches_model(self, model):
        if model == self.model:
            return True
        if not isinstance(model, str) or not model.startswith(self.model + '-'):
            return False
        # The API can resolve an alias to a dated snapshot of the same model.
        try:
            date.fromisoformat(model[len(self.model) + 1:])
        except ValueError:
            return False
        return True

    def summary(self):
        return summarize_responses(self.root, self.role, self.model, self.effort)


def summarize_responses(root, role, model, effort):
    totals, attempts, usage_issues = {}, {}, []
    retrievals = cancellations = 0
    ledger = Path(root) / 'responses_calls.jsonl'
    for line in ledger.read_text().splitlines() if ledger.is_file() else ():
        event = json.loads(line)
        attempts[event['attempt_id']] = event
        retrievals += event.get('phase') == 'retrieval_started'
        cancellations += event.get('phase') == 'queue_cancellation_started'
    responses = set()
    accepted = active = unknown = rejected = compactions = 0
    for event in attempts.values():
        accepted += event['state'] == 'turn_complete'
        active += event['state'] == 'request_started'
        unknown += event['state'] == 'outcome_unknown'
        rejected += event['state'] == 'turn_rejected'
        compactions += event.get('compactions', 0)
        response_id = event.get('response_id')
        if not response_id:
            if event['state'] == 'turn_rejected':
                usage_issues.append({'code': 'no_response_usage', 'attempt_id': event['attempt_id']})
            continue
        if response_id in responses:
            usage_issues.append({'code': 'duplicate_response_id', 'response_id': response_id})
            continue
        responses.add(response_id)
        if 'usage' not in event:
            usage_issues.append({'code': 'missing_response_usage', 'response_id': response_id})
        else:
            add_usage(totals, event['usage'])
    return {
        'transport': TRANSPORT, 'role': role, 'model': model, 'effort': effort,
        'model_attempts': len(attempts), 'http_attempts': len(attempts) + retrievals + cancellations,
        'retrieval_requests': retrievals, 'queue_cancellation_requests': cancellations,
        'structured_responses_accepted': accepted, 'completed_turns': accepted,
        'action_responses_accepted': accepted if role == 'policy' else 0,
        'native_failed_turns': rejected, 'outcome_unknown': unknown, 'active_requests': active,
        'usage_reported': totals, 'usage_issues': usage_issues,
        'captured_metadata_consistent': not usage_issues and not unknown and not active,
        'reported_native_responses': len(responses), 'compaction_items': compactions,
        'models': [{'model': model, 'effort': effort, 'model_attempts': len(attempts),
                    'usage_reported': totals, 'reported_native_responses': len(responses)}],
        'usage_scope': 'official_responses_usage_deduplicated_by_response_id_including_reported_compaction',
        'bill_amount': None,
    }
