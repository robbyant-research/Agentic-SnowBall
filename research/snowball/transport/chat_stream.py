"""Read a complete Chat Completions stream and return only its visible reply."""

from hashlib import sha256
import json
import time

from .chat_wire import valid_response_id
from .event_stream import event_frames


def _choice(chunk, finished, *, native_tool_calls):
    choices = chunk.get('choices')
    if not isinstance(choices, list) or len(choices) > 1:
        raise ValueError('Expected one Chat completion choice')
    if not choices:
        return None
    choice = choices[0]
    if not isinstance(choice, dict) or type(choice.get('index')) is not int or choice['index'] != 0 or finished:
        raise ValueError('Unexpected choice in Chat completion stream')
    delta = choice.get('delta')
    if (not isinstance(delta, dict) or delta.get('role') not in (None, 'assistant')
            or (delta.get('tool_calls') and not native_tool_calls)
            or delta.get('function_call') is not None
            or delta.get('refusal') is not None):
        raise ValueError('Unexpected output in Chat completion stream')
    return choice


class _StreamedFunction:
    """Assemble the public fields of one native function at choice index zero."""

    def __init__(self):
        self.identity = None
        self.kind = None
        self.name = []
        self.arguments = []
        self.empty_id_placeholders = 0

    def add(self, calls):
        if not isinstance(calls, list) or len(calls) > 1:
            raise ValueError('Expected one native Chat function in a stream delta')
        if not calls:
            return
        call, = calls
        if not isinstance(call, dict) or type(call.get('index')) is not int or call['index'] != 0:
            raise ValueError('Unexpected native Chat function index')
        identity, kind = call.get('id'), call.get('type')
        if identity == '' and self.identity is not None:
            # Some gateways emit an empty ID on continuations of an already bound tool.
            self.empty_id_placeholders += 1
        elif identity is not None:
            if not isinstance(identity, str) or not identity or self.identity not in (None, identity):
                raise ValueError('Native Chat function identity changed')
            self.identity = identity
        if kind is not None:
            if kind != 'function':
                raise ValueError('Unsupported native Chat tool type in stream')
            self.kind = kind
        function = call.get('function')
        if function is None:
            return
        if not isinstance(function, dict):
            raise ValueError('Malformed native Chat function fields')
        for field, fragments in (('name', self.name), ('arguments', self.arguments)):
            value = function.get(field)
            if value is not None:
                if not isinstance(value, str):
                    raise ValueError('Malformed native Chat function fragment')
                fragments.append(value)

    def complete(self):
        name, arguments = ''.join(self.name), ''.join(self.arguments)
        if self.identity is None or self.kind is None or not name or not arguments:
            raise ValueError('Chat stream ended without a complete native function')
        return {'id': self.identity, 'type': self.kind, 'function': {'name': name, 'arguments': arguments}}


def read_inline_chat(lines, *, model, deadline, accept, diagnostics, aliases=(), native_tool_calls=False):
    """Read the visible reply and record structural progress without saving event bodies."""
    identity, received_model, role, finish, usage = None, None, None, None, None
    expected_models = (model, *aliases)
    visible = []
    function = _StreamedFunction() if native_tool_calls else None
    digest = sha256()
    diagnostics.update(stage='event_read', events=0, visible_chars=0, tool_deltas=0,
                       terminal_marker=False, usage_received=False)
    for event, raw in event_frames(lines):
        diagnostics['events'] += 1
        if time.monotonic() > deadline:
            raise TimeoutError('Chat completion stream exceeded its deadline')
        frame = raw.encode()
        digest.update(len(frame).to_bytes(8, 'big'))
        digest.update(frame)
        if raw == '[DONE]' and event in (None, 'message'):
            diagnostics.update(stage='terminal_choice', terminal_marker=True)
            if identity is None or finish is None:
                raise ValueError('Chat completion stream ended without a complete choice')
            message = {'role': role, 'content': ''.join(visible)}
            if function is not None:
                diagnostics.update(stage='terminal_function', function_id_seen=function.identity is not None,
                                   function_type_seen=function.kind is not None,
                                   function_name_seen=any(function.name), function_arguments_seen=any(function.arguments),
                                   empty_function_id_placeholders=function.empty_id_placeholders)
                message['tool_calls'] = [function.complete()]
            payload = {
                'id': identity, 'model': received_model, 'object': 'chat.completion', 'usage': usage,
                'choices': [{'index': 0, 'finish_reason': finish, 'message': message}],
            }
            return payload, digest.hexdigest()
        diagnostics['stage'] = 'event_json'
        chunk = json.loads(raw)
        diagnostics['stage'] = 'event_envelope'
        if (event not in (None, 'message') or not isinstance(chunk, dict) or chunk.get('error')
                or chunk.get('object') != 'chat.completion.chunk' or chunk.get('model') not in expected_models
                or not valid_response_id(chunk.get('id'))):
            raise ValueError('Invalid Chat completion stream envelope')
        diagnostics['stage'] = 'response_identity'
        if identity is None:
            identity, received_model = chunk['id'], chunk['model']
            accept(identity, sha256(frame).hexdigest())
        elif chunk['id'] != identity or chunk['model'] != received_model:
            raise ValueError('Chat completion stream response identity changed')
        diagnostics['stage'] = 'choice_delta'
        choice = _choice(chunk, finish is not None, native_tool_calls=native_tool_calls)
        if choice is not None:
            delta = choice['delta']
            role = delta.get('role') or role
            content = delta.get('content')
            finish = choice.get('finish_reason')
            if (content is not None and not isinstance(content, str)) or (
                    finish is not None and not isinstance(finish, str)):
                raise ValueError('Malformed visible Chat completion fields')
            if content:
                visible.append(content)
                diagnostics['visible_chars'] += len(content)
            if function is not None and delta.get('tool_calls') is not None:
                diagnostics['stage'] = 'function_delta'
                diagnostics['tool_deltas'] += 1
                function.add(delta['tool_calls'])
        if chunk.get('usage') is not None:
            diagnostics['stage'] = 'usage'
            if usage is not None:
                raise ValueError('Repeated Chat completion stream usage')
            usage = chunk['usage']
            diagnostics['usage_received'] = True
        diagnostics['stage'] = 'event_read'
    diagnostics['stage'] = 'missing_terminal_marker'
    raise ValueError('Chat completion stream ended without a terminal marker')
