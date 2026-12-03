"""Encode Responses requests and project provider replies onto the host contract."""

import base64
import hashlib
import json

from ..native_usage import token_values


class ResponsesFailure(RuntimeError):
    """The API turn supplied no admissible host-tool reply."""


def response_usage(raw):
    if not isinstance(raw, dict):
        return None
    input_details = raw.get('input_tokens_details') or {}
    output_details = raw.get('output_tokens_details') or {}
    if not isinstance(input_details, dict) or not isinstance(output_details, dict):
        return None
    try:
        return token_values({
            'input_tokens': raw.get('input_tokens'),
            'output_tokens': raw.get('output_tokens'),
            'cached_input_tokens': input_details.get('cached_tokens', 0),
            'cache_write_input_tokens': input_details.get('cache_write_tokens', 0),
            'reasoning_output_tokens': output_details.get('reasoning_tokens', 0),
            'total_tokens': raw.get('total_tokens'),
        })
    except ValueError:
        return None


def response_payload(settings, *, prompt, instructions, schema, images, previous_response_id):
    """Keep the same host JSON and ordered JPEGs as the native CLI transport."""
    content = [{'type': 'input_text', 'text': prompt}]
    for image in images:
        data = image.read_bytes()
        if hashlib.sha256(data).hexdigest() != image.stem:
            raise ResponsesFailure('The archived JPEG differs from its registered digest')
        encoded = base64.b64encode(data).decode('ascii')
        content.append({'type': 'input_image', 'image_url': f'data:image/jpeg;base64,{encoded}',
                        'detail': 'high'})
    payload = {'model': settings.model}
    if settings.effort is not None:
        payload['reasoning'] = {'effort': settings.effort}
    payload.update({
        'service_tier': settings.tier,
        'instructions': instructions,
        'input': [{'role': 'user', 'content': content}],
        'text': {'format': {'type': 'json_schema', 'name': 'snowball_host_tool',
                            'strict': True, 'schema': schema}},
        'store': True,
        'truncation': 'disabled',
        'max_output_tokens': settings.max_output_tokens,
    })
    if previous_response_id is not None:
        payload['previous_response_id'] = previous_response_id
    if settings.compact_threshold is not None:
        payload['context_management'] = [{
            'type': 'compaction', 'compact_threshold': settings.compact_threshold,
        }]
    if settings.background:
        payload.update(background=True, stream=True)
    elif settings.inline_stream:
        payload.update(background=False, stream=True)
    return payload


def encode_payload(payload):
    return json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode()


def _json_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('Duplicate key in structured response')
    return obj


def _reject_constant(value):
    raise ResponsesFailure(f'Unexpected nonfinite number {value}')


def parse_visible_tool(data, allowed):
    # Only the item type is read on reasoning and compaction items.
    messages = [
        item for item in data['output']
        if item['type'] not in ('reasoning', 'compaction')
    ]
    if (len(messages) != 1 or messages[0]['type'] != 'message'
            or messages[0].get('role') != 'assistant'
            or messages[0].get('status') != 'completed'):
        raise ResponsesFailure('Expected one completed structured assistant reply')
    parts = messages[0]['content']
    if len(parts) != 1 or parts[0]['type'] != 'output_text':
        raise ResponsesFailure('Structured replay text is missing')
    result = json.loads(parts[0]['text'], object_pairs_hook=_json_object, parse_constant=_reject_constant)
    if (not isinstance(result, dict) or set(result) != {'tool', 'arguments_json'}
            or result['tool'] not in allowed or not isinstance(result['arguments_json'], str)):
        raise ResponsesFailure('Invalid host tool reply')
    arguments = result['arguments_json']
    try:
        parsed = json.loads(arguments, object_pairs_hook=_json_object, parse_constant=_reject_constant)
    except json.JSONDecodeError:
        # The policy can reject malformed inner arguments in the same session.
        return result['tool'], arguments
    if not isinstance(parsed, dict):
        raise ResponsesFailure('Expected an object containing host tool arguments')
    return result['tool'], arguments


def public_response(data):
    """Preserve exact provider text and item identities without storing reasoning."""
    items = []
    for item in data.get('output', []):
        if not isinstance(item, dict) or not isinstance(item.get('type'), str):
            raise ResponsesFailure('Unrecognized provider output item')
        record = {key: item[key] for key in ('type', 'id') if key in item}
        if item['type'] == 'message':
            record.update(role=item.get('role'), status=item.get('status'), content=[
                {key: part[key] for key in ('type', 'text', 'refusal') if key in part}
                for part in item.get('content', [])
            ])
        items.append(record)
    return {
        'id': data.get('id'), 'previous_response_id': data.get('previous_response_id'),
        'status': data.get('status'), 'model': data.get('model'),
        'service_tier': data.get('service_tier'), 'output': items,
    }


def reported_error(response):
    try:
        data = response.json()
        error = data.get('error') if isinstance(data, dict) else None
    except ValueError:
        error = None
    if not isinstance(error, dict):
        return {}
    return {k: error[k] for k in ('type', 'code', 'param')
            if isinstance(error.get(k), str) and len(error[k]) <= 100}
