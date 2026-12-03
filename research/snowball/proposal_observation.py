"""Bind a recorded gateway tool to the public observation in its request."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from .contracts import STATIC_KEYS
from .transport.chat_wire import host_reply


SAMPLE_FIELDS = (
    'env_step', 'remaining_steps', 'control_elapsed_s', 'state',
    'canonical_state', 'measured_finger_joints_m',
)
DIAGNOSTIC_TOOLS = ('move_eef', 'hold', 'move_eef_stages', 'plan_motion')


def load_anchor(reference, *, runs, request, proposal, public_response):
    path = Path(reference['path']).resolve()
    if path.parent.name != 'events' or path.parents[2] != runs.resolve():
        raise ValueError('Expected a public observation in a known run')
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != reference['sha256']:
        raise ValueError('Frozen proposal observation changed')
    record = json.loads(raw)
    if (record['id'] != request['observed'] or record['id'] != f'{path.parents[1].name}:{path.stem}'
            or record['visibility'] != 'policy' or record['kind'] != 'observation'):
        raise ValueError('Proposal names a different public observation')
    reply = json.loads(Path(public_response).read_bytes())
    if (proposal['tool'] not in DIAGNOSTIC_TOOLS or reply['id'] != proposal['response_id']
            or not isinstance(proposal['arguments'], dict)):
        raise ValueError('Expected an acknowledged public motion or planning proposal')
    host, _ = host_reply(reply, {'model': proposal['model'], 'reported_model': proposal['model']},
                         DIAGNOSTIC_TOOLS, proposal['attempt_id'], proposal['usage'])
    function = host['choices'][0]['message']['tool_calls'][0]['function']
    if function['name'] != proposal['tool'] or json.loads(function['arguments']) != proposal['arguments']:
        raise ValueError('The proposed arguments differ from the native reply')
    return record


def matching_public_state(expected, actual):
    return {
        'body_and_clock': all(expected[field] == actual[field] for field in SAMPLE_FIELDS),
        'receiving_dependencies': all(expected['dependencies'].get(k) == actual['dependencies'].get(k)
                                      for k in STATIC_KEYS),
    }
