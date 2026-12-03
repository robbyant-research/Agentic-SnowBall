"""Read one Responses event stream without retaining opaque output items."""

from hashlib import sha256
import json
import time

from .event_stream import event_frames as _frames
from .response_readback import valid_response_id


TERMINALS = {
    'response.completed': 'completed',
    'response.failed': 'failed',
    'response.incomplete': 'incomplete',
    'response.cancelled': 'cancelled',
}


def read_inline_response(lines, deadline, accept):
    """Record creation before accepting a single matching terminal response."""
    identity, terminal = None, None
    for event, raw in _frames(lines):
        if time.monotonic() > deadline:
            raise TimeoutError('Responses stream exceeded its deadline')
        if raw == '[DONE]':
            break
        obj = json.loads(raw)
        kind = obj.get('type', event) if isinstance(obj, dict) else None
        if not isinstance(kind, str) or (event is not None and event != kind):
            raise ValueError('Responses stream event type differs from its envelope')
        if kind in ('ping', 'heartbeat'):
            continue
        if terminal is not None or kind == 'error':
            raise ValueError('Responses stream contains mixed or error events')
        if kind == 'response.created':
            value = obj.get('response')
            if identity is not None or not isinstance(value, dict) or not valid_response_id(value.get('id')):
                raise ValueError('Responses stream creation is missing or ambiguous')
            identity = value['id']
            accept(value)
        elif kind in TERMINALS:
            value = obj.get('response')
            if (identity is None or not isinstance(value, dict) or value.get('id') != identity
                    or value.get('status') != TERMINALS[kind]):
                raise ValueError('Responses terminal event does not match the accepted response')
            terminal = value, kind, sha256(raw.encode()).hexdigest()
        else:
            response = obj.get('response')
            response_id = response.get('id') if isinstance(response, dict) else obj.get('response_id')
            if response_id is not None and response_id != identity:
                raise ValueError('Responses stream contains another response identity')
    if terminal is None:
        raise ValueError('Responses stream ended without a verified terminal event')
    return terminal
