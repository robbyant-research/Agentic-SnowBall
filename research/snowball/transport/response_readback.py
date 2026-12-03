"""Read the identity and final status of an accepted background response."""

import json
import re
import time

import httpx


PENDING_STATUSES = frozenset({'queued', 'in_progress'})
TERMINAL_STATUSES = frozenset({'completed', 'failed', 'cancelled', 'incomplete'})


def valid_response_id(value):
    return isinstance(value, str) and re.fullmatch(r'resp_[A-Za-z0-9_-]+', value) is not None


def read_created_response(lines, deadline):
    """Consume SSE through the first response.created event."""
    data = []
    for line in lines:
        if time.monotonic() >= deadline:
            break
        if isinstance(line, bytes):
            line = line.decode('utf-8')
        line = line.rstrip('\r\n')
        if line.startswith('data:'):
            data.append(line[5:].removeprefix(' '))
        elif not line and data:
            event = json.loads('\n'.join(data))
            data.clear()
            if isinstance(event, dict) and event.get('type') == 'response.created':
                response = event.get('response')
                if isinstance(response, dict) and valid_response_id(response.get('id')):
                    return response
                break
    return None


def retrieve_response(http, endpoint, response_id, *, deadline, record):
    """Poll a single accepted ID, with no creation or cancellation request."""
    if not valid_response_id(response_id):
        raise ValueError('Expected an accepted provider response ID')
    delay = 2
    target = f'{endpoint}/{response_id}'
    while (remaining := deadline - time.monotonic()) > 0:
        record({'state': 'retrieval_started'})
        try:
            response = http.get(target, timeout=min(20, remaining), follow_redirects=False)
        except httpx.TransportError as error:
            record({'state': 'retrieval_error', 'error_type': type(error).__name__})
        else:
            evidence = {'http_status': response.status_code, 'request_id': response.headers.get('x-request-id')}
            if response.is_success:
                try:
                    result = response.json()
                except ValueError:
                    record({'state': 'retrieval_error', **evidence, 'error_type': 'MalformedJSON'})
                else:
                    if not isinstance(result, dict) or result.get('id') != response_id:
                        record({'state': 'retrieval_error', **evidence, 'error_type': 'ResponseIdentityMismatch'})
                        raise ValueError('Readback returned a different response ID')
                    status = result.get('status')
                    record({'state': 'retrieval_received', **evidence, 'status': status})
                    if isinstance(status, str) and status in TERMINAL_STATUSES:
                        return response
                    if not isinstance(status, str) or status not in PENDING_STATUSES:
                        raise ValueError('Readback returned an unrecognized response status')
            else:
                record({'state': 'retrieval_error', **evidence})
                if response.status_code not in (404, 408, 429) and response.status_code < 500:
                    raise ValueError('The accepted response could not be retrieved')
                retry_after = response.headers.get('retry-after', '')
                if retry_after.isascii() and retry_after.isdecimal():
                    delay = max(delay, int(retry_after))
        time.sleep(min(delay, max(0, deadline - time.monotonic())))
        delay = min(delay * 1.5, 15)
    raise TimeoutError('The accepted response did not reach a terminal state before the deadline')
