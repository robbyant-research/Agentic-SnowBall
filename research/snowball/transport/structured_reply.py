"""Normalize one visible structured proposal into the host's tool contract."""

import base64
from hashlib import sha256
import json


class HistoryTransportFailure(RuntimeError):
    """The provider supplied no admissible host tool."""


def encode_request(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def encoded_jpeg(path):
    data = path.read_bytes()
    if sha256(data).hexdigest() != path.stem:
        raise HistoryTransportFailure('The archived JPEG differs from its registered digest')
    return base64.b64encode(data).decode('ascii')


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise HistoryTransportFailure('Duplicate JSON field in host arguments')
    return obj


def _constant(_):
    raise HistoryTransportFailure('Nonfinite number in host arguments')


def host_tool(response_id, model, text, allowed, attempt, usage):
    value = json.loads(text, object_pairs_hook=_object, parse_constant=_constant)
    if (not isinstance(value, dict) or set(value) != {'tool', 'arguments_json'}
            or value['tool'] not in allowed or not isinstance(value['arguments_json'], str)):
        raise HistoryTransportFailure('Invalid host tool or arguments')
    arguments = value['arguments_json']
    try:
        decoded = json.loads(arguments, object_pairs_hook=_object, parse_constant=_constant)
    except json.JSONDecodeError:
        decoded = {}  # The host has a separate argument repair path.
    if not isinstance(decoded, dict):
        raise HistoryTransportFailure('Expected a JSON object containing host arguments')
    return host_call(response_id, model, value['tool'], arguments, attempt, usage)


def host_call(response_id, model, name, arguments, attempt, usage):
    """Expose an admitted proposal under the host attempt's identity."""
    return {'id': response_id, 'model': model, 'choices': [{
        'message': {'role': 'assistant', 'content': None, 'tool_calls': [{
            'id': attempt, 'type': 'function', 'function': {'name': name, 'arguments': arguments},
        }]}, 'finish_reason': 'tool_calls',
    }], 'usage': usage or {}}
