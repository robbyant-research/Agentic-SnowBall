"""Public Anthropic Messages wire format and host-tool conversion."""

from __future__ import annotations

import re

from ..native_usage import token_values
from .structured_reply import HistoryTransportFailure, encode_request, encoded_jpeg, host_tool


API_VERSION = '2026-10-21'
MAX_REQUEST_BYTES = 128_000_000
MAX_REQUEST_IMAGES = 600
ARCHIVE = 'anthropic'
PATH = '/messages'
REQUEST_ID_HEADERS = ('request-id',)
HEADERS = {'anthropic-version': API_VERSION}


def authentication(key):
    return {'x-api-key': key}


def request_body(contract, instructions, schema, prompt, images, history):
    """Encode one complete Messages request and return the new user turn."""
    content = [{'type': 'text', 'text': prompt}]
    for image in images:
        encoded = encoded_jpeg(image)
        if len(encoded) > 10_000_000:
            raise HistoryTransportFailure('A submitted JPEG exceeds the first-party encoded image limit')
        content.append({'type': 'image', 'source': {
            'type': 'base64', 'media_type': 'image/jpeg', 'data': encoded,
        }})
    user = {'role': 'user', 'content': content}
    output = {'format': {'type': 'json_schema', 'schema': schema}}
    if contract['effort'] is not None:
        output['effort'] = contract['effort']
    request = {
        'model': contract['model'], 'max_tokens': contract['max_output_tokens'], 'system': instructions,
        'output_config': output,
        'messages': [*history, user],
    }
    return encode_request(request), user


def public_reply(value):
    """Keep visible text and protocol identities, discarding opaque content."""
    if not isinstance(value, dict) or not isinstance(value.get('content'), list):
        raise HistoryTransportFailure('Expected a Messages response with content blocks')
    content = []
    for block in value['content']:
        if not isinstance(block, dict) or not isinstance(block.get('type'), str):
            raise HistoryTransportFailure('Unknown Messages content block')
        item = {'type': block['type']}
        if block['type'] == 'text':
            visible = block.get('text')
            item['text'] = visible if isinstance(visible, str) else None
        content.append(item)
    return {**{key: value.get(key) for key in ('id', 'model', 'type', 'role', 'stop_reason')},
            'content': content}


def valid_response_id(value):
    return isinstance(value, str) and re.fullmatch(r'msg_[A-Za-z0-9_-]+', value) is not None


def output_types(record):
    return [block['type'] for block in record['content']]


def explicit_failure(status, payload):
    error = payload.get('error', {})
    name = error.get('type') if isinstance(error, dict) else None
    if (isinstance(name, str) and re.fullmatch(r'[a-z_]{1,100}', name)
            and payload.get('type') == 'error' and 'id' not in payload and 'content' not in payload
            and (400 <= status < 500 and status != 408 or status == 529 and name == 'overloaded_error')):
        return name
    return None


def host_reply(record, contract, allowed, attempt, usage):
    blocks = [block for block in record['content'] if block['type'] not in ('thinking', 'redacted_thinking')]
    if (not valid_response_id(record['id']) or record['model'] != contract['reported_model']
            or record['type'] != 'message'
            or record['role'] != 'assistant' or record['stop_reason'] != 'end_turn'
            or len(blocks) != 1 or blocks[0]['type'] != 'text' or not isinstance(blocks[0]['text'], str)):
        raise HistoryTransportFailure('Expected one completed structured reply from the pinned Messages model')
    reply = host_tool(record['id'], contract['model'], blocks[0]['text'], allowed, attempt, usage)
    return reply, {'role': 'assistant', 'content': blocks}


def reported_usage(value):
    """Messages reports uncached input, cache writes and cache reads separately."""
    if not isinstance(value, dict):
        return None
    raw_input = value.get('input_tokens')
    written = value.get('cache_creation_input_tokens', 0)
    hit = value.get('cache_read_input_tokens', 0)
    output = value.get('output_tokens')
    details = value.get('output_tokens_details') or {}
    reasoning = details.get('thinking_tokens', 0) if isinstance(details, dict) else None
    if (any(type(n) is not int or n < 0 for n in (raw_input, written, hit, output, reasoning))
            or reasoning > output):
        return None
    return token_values({'input_tokens': raw_input + written + hit, 'output_tokens': output,
                         'cached_input_tokens': hit, 'cache_write_input_tokens': written,
                         'reasoning_output_tokens': reasoning})
