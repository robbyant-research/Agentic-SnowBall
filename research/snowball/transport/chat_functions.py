"""Preserve native Chat function identities and their public results."""

import json
import re

from .structured_reply import HistoryTransportFailure, _constant, _object, host_call


def public_tool_calls(calls):
    """Project only the visible function name, arguments and protocol identity."""
    if not isinstance(calls, list):
        return None
    projected = []
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get('function'), dict):
            return None
        function = call['function']
        projected.append({
            **{key: call.get(key) if isinstance(call.get(key), str) else None for key in ('id', 'type')},
            'function': {key: function.get(key) if isinstance(function.get(key), str) else None
                         for key in ('name', 'arguments')},
        })
    return projected


def accept_function(record, choice, model, allowed, attempt, usage):
    calls = choice.get('tool_calls')
    if (choice['finish_reason'] != 'tool_calls' or choice['content'] not in (None, '')
            or choice.get('legacy_function_call') or choice.get('non_text_content')
            or not isinstance(calls, list) or len(calls) != 1):
        raise HistoryTransportFailure('Expected exactly one native Chat function call')
    call, = calls
    identity, function = call['id'], call['function']
    name, arguments = function['name'], function['arguments']
    # Chat-compatible providers can assign different prefixes to the same opaque ID field.
    if (call['type'] != 'function' or not isinstance(identity, str)
            or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', identity) is None
            or name not in allowed or not isinstance(arguments, str)):
        raise HistoryTransportFailure('Invalid native Chat function identity or name')
    decoded = json.loads(arguments, object_pairs_hook=_object, parse_constant=_constant)
    if not isinstance(decoded, dict):
        raise HistoryTransportFailure('Expected a JSON object containing native function arguments')
    reply = host_call(record['id'], model, name, arguments, attempt, usage)
    return reply, {'role': 'assistant', 'content': None, 'tool_calls': [call]}


def bind_tool_result(prompt, history):
    """Send a host receipt once, under the immediately preceding provider tool ID."""
    payload = json.loads(prompt)
    receipts = [message for message in payload['conversation'] if message['role'] == 'tool']
    if not history and not receipts:
        return prompt, history
    if not history or len(receipts) != 1 or history[-1]['role'] != 'assistant':
        raise HistoryTransportFailure('Native Chat history requires the preceding tool result')
    call, = history[-1]['tool_calls']
    receipt, = receipts
    content = receipt['content']
    if isinstance(content, list):
        # Image identities stay in this receipt. JPEGs travel in the user media container.
        content = json.dumps(content, ensure_ascii=False)
    if not isinstance(content, str):
        raise HistoryTransportFailure('Native Chat tool results require visible content')
    payload['conversation'] = [message for message in payload['conversation'] if message['role'] != 'tool']
    native = {'role': 'tool', 'tool_call_id': call['id'], 'content': content}
    return json.dumps(payload, ensure_ascii=False), [*history, native]
