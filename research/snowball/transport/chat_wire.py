"""Chat Completions wire format for compatible HTTPS endpoints."""

import json
import re

from ..native_usage import token_values
from .chat_functions import accept_function, public_tool_calls
from .structured_reply import HistoryTransportFailure, _constant, _object, encode_request, encoded_jpeg, host_tool


ARCHIVE = 'chat'
PATH = '/chat/completions'
REQUEST_ID_HEADERS = ('x-request-id', 'request-id')
HEADERS = {}
OMITTED_IMAGE_TEXT = ('Earlier JPEG attachments are omitted from this request. '
                      'Their archived references remain in the preceding text.')
_JSON_STRINGS_AND_WHITESPACE = re.compile(r'"(?:[^"\\]|\\.)*"|[ \t\r\n]+')


def authentication(key):
    return {'Authorization': f'Bearer {key}'}


def _request(contract, instructions, schema, prompt, images, history):
    content = [{'type': 'text', 'text': prompt}]
    for image in images:
        content.append({'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + encoded_jpeg(image)}})
    user = {'role': 'user', 'content': content}
    system = {'role': 'system', 'content': instructions}
    request = {
        'model': contract['model'], 'max_tokens': contract['max_output_tokens'],
        'messages': [system, *history, user],
    }
    if contract.get('native_tool_calls'):
        request.update(tools=schema, tool_choice='required', parallel_tool_calls=False)
    else:
        request['response_format'] = {'type': 'json_schema', 'json_schema': {
            'name': 'snowball_host_tool', 'strict': True, 'schema': schema,
        }}
    if contract['effort'] is not None:
        request['reasoning_effort'] = contract['effort']
    if contract.get('inline_stream'):
        request['stream'] = True
        request['stream_options'] = {'include_usage': True}
    return request, user


def request_body(contract, instructions, schema, prompt, images, history):
    request, user = _request(contract, instructions, schema, prompt, images, history)
    return encode_request(request), user


def bounded_request_body(contract, instructions, schema, prompt, images, history, image_cutoff):
    """Fit old JPEG packets oldest first, preserving text and all new JPEGs."""
    request, user = _request(contract, instructions, schema, prompt, images, [])
    projected = list(history)
    # Each inserted message contributes its encoded length and one delimiter.
    size = len(encode_request(request)) + sum(len(encode_request(message)) + 1 for message in projected)
    user_messages = (
        (index, message) for index, message in enumerate(projected) if message['role'] == 'user'
    )
    image_packets = [
        (turn, index, sum(part['type'] == 'image_url' for part in message['content']))
        for turn, (index, message) in enumerate(user_messages, start=1)
    ]
    image_count = len(images) + sum(count for _, _, count in image_packets)
    byte_limit = contract['max_request_bytes']
    image_limit = contract['max_request_images']
    for turn, index, count in image_packets:
        if size <= byte_limit and (image_limit is None or image_count <= image_limit):
            break
        if not count:
            continue
        original = projected[index]
        text = [part for part in original['content'] if part['type'] != 'image_url']
        text.append({'type': 'text', 'text': OMITTED_IMAGE_TEXT})
        projected[index] = {**original, 'content': text}
        size += len(encode_request(projected[index])) - len(encode_request(original))
        image_count -= count
        image_cutoff = turn
    request['messages'][1:1] = projected
    return encode_request(request), user, projected, image_count, image_cutoff


def _compact_json(text, *, envelope):
    """Remove only insignificant whitespace from a structured host string."""
    try:
        value = json.loads(text, object_pairs_hook=_object, parse_constant=_constant)
    except (ValueError, HistoryTransportFailure, RecursionError):
        return text
    if envelope:
        if not isinstance(value, dict) or not isinstance(value.get('conversation'), list):
            return text
    elif not isinstance(value, (dict, list)):
        return text
    return _JSON_STRINGS_AND_WHITESPACE.sub(
        lambda match: match[0] if match[0].startswith('"') else '', text
    )


def compact_host_json(body):
    """Compact the wire copy of host envelopes and tool results."""
    request = json.loads(body)
    changed = 0
    for message in request['messages']:
        envelope = message['role'] == 'user'
        if envelope:
            item, key = message['content'][0], 'text'
        elif message['role'] == 'tool':
            item, key = message, 'content'
        else:
            continue
        compacted = _compact_json(item[key], envelope=envelope)
        changed += compacted != item[key]
        item[key] = compacted
    return (encode_request(request) if changed else body), changed


def public_reply(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get('choices'), list):
        raise HistoryTransportFailure('Expected a Chat Completions response with choices')
    choices = []
    for choice in payload['choices']:
        message = choice.get('message') if isinstance(choice, dict) else None
        if not isinstance(message, dict):
            raise HistoryTransportFailure('Chat completion has no assistant message')
        content = message.get('content')
        projected = {
            'index': choice.get('index'), 'finish_reason': choice.get('finish_reason'),
            'role': message.get('role'), 'content': content if isinstance(content, str) else None,
            'refused': message.get('refusal') is not None,
            'used_tool': bool(message.get('tool_calls')) or message.get('function_call') is not None,
        }
        if message.get('tool_calls') is not None:
            projected['tool_calls'] = public_tool_calls(message['tool_calls'])
        if message.get('function_call') is not None:
            projected['legacy_function_call'] = True
        if content is not None and not isinstance(content, str):
            projected['non_text_content'] = True
        choices.append(projected)
    return {'id': payload.get('id'), 'model': payload.get('model'), 'object': payload.get('object'),
            'choices': choices, 'has_error': bool(payload.get('error'))}


def valid_response_id(value):
    return isinstance(value, str) and re.fullmatch(r'chatcmpl[-_][A-Za-z0-9_-]+', value) is not None


def output_types(record):
    return ['tool_call' if choice.get('tool_calls') else 'message' for choice in record['choices']]


def explicit_failure(status, payload):
    error = payload.get('error', {})
    name = error.get('type') if isinstance(error, dict) else None
    if (400 <= status < 500 and status != 408 and not any(field in payload for field in ('id', 'choices'))
            and isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9_.-]{1,100}', name)):
        return name
    return None


def host_reply(record, contract, allowed, attempt, usage):
    choices = record['choices']
    reported = (contract['reported_model'], *contract.get('reported_model_aliases', ()))
    if (not valid_response_id(record['id']) or record['model'] not in reported
            or record['object'] != 'chat.completion' or record['has_error'] or len(choices) != 1):
        raise HistoryTransportFailure('Expected one Chat completion from the pinned model')
    choice = choices[0]
    if choice['index'] != 0 or choice['role'] != 'assistant' or choice['refused']:
        raise HistoryTransportFailure('Expected one visible Chat assistant reply')
    if contract.get('native_tool_calls'):
        return accept_function(record, choice, contract['model'], allowed, attempt, usage)
    text = choice['content']
    if choice['finish_reason'] != 'stop' or choice['used_tool'] or not isinstance(text, str):
        raise HistoryTransportFailure('Expected one completed visible structured reply from Chat Completions')
    reply = host_tool(record['id'], contract['model'], text, allowed, attempt, usage)
    return reply, {'role': 'assistant', 'content': text}


def reported_usage(value):
    if not isinstance(value, dict):
        return None
    input_tokens = value.get('prompt_tokens')
    output_tokens = value.get('completion_tokens')
    if any(type(n) is not int or n < 0 for n in (input_tokens, output_tokens)):
        return None
    provider_total = value.get('total_tokens')
    if provider_total is not None and provider_total != input_tokens + output_tokens:
        return None
    prompt = value.get('prompt_tokens_details') or {}
    completion = value.get('completion_tokens_details') or {}
    if not isinstance(prompt, dict) or not isinstance(completion, dict):
        return None
    cached = prompt.get('cached_tokens', 0)
    reasoning = completion.get('reasoning_tokens', 0)
    if (type(cached) is not int or not 0 <= cached <= input_tokens
            or type(reasoning) is not int or not 0 <= reasoning <= output_tokens):
        return None
    return token_values({'input_tokens': input_tokens, 'output_tokens': output_tokens,
                         'cached_input_tokens': cached, 'cache_write_input_tokens': 0,
                         'reasoning_output_tokens': reasoning})
