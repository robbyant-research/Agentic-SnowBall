"""Reuse a proven native delivery only for the same zero-motion planning failure."""
from __future__ import annotations

import hashlib
import json

from .native_usage import retained_user_input


def fingerprint(value):
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False
    ).encode()).hexdigest()


def planning_scope(planning, observation_id, receipt_id, observations, context, attachments, versions):
    """New physical evidence or a new knowledge view makes the earlier delivery ineligible."""
    arm = planning.get('arm')
    start = planning.get('start_joint_angles_rad')
    if (arm not in ('left', 'right') or not observation_id
            or planning.get('before_observation_id') != observation_id
            or not isinstance(start, (list, tuple)) or not start
            or planning.get('path_returned') is not False
            or planning.get('executed_actions') != 0):
        return None
    return fingerprint({
        'arm': arm, 'failure': planning['status'], 'observation': observation_id,
        'receipt': receipt_id, 'measurements': observations,
        'start': start, 'start_kind': planning.get('start_kind'),
        'start_source': planning.get('start_source'), 'context': context,
        'attachments': attachments, 'versions': versions,
    })


def last_planning_candidate(pending, scope, prior, delivery):
    """A pointer needs both an unchanged source scope and current native continuity."""
    if (pending['source'] != 'planning_no_path' or scope is None
            or prior is None or prior['scope'] != scope or not delivery
            or delivery.get('native_session_id') != prior['session']
            or delivery.get('automatic_context_window') != prior['window']
            or delivery.get('automatic_statement_in_context') != prior['input']):
        return None
    return prior


def statement_identity(answer):
    records = answer.get('records', ())
    if len(records) != 1 or not records[0].get('statement_complete'):
        return None
    # A different qualification, parameter, warning or provenance remains a new statement.
    record = {key: value for key, value in records[0].items()
              if key not in ('retrieval', 'continuation')}
    return {'id': record['id'], 'revision': record['revision'], 'sha256': fingerprint(record)}


def retained_planning_statement(proof, thread, current_input, statement_input):
    if (not retained_user_input(proof, thread, current_input)
            or not retained_user_input(proof, thread, statement_input)):
        return {}
    return {'automatic_statement_in_context': statement_input,
            'automatic_context_window': proof['window'], 'input_sha256': current_input,
            'automatic_context_usage': proof.get('usage')}


def can_send_pointer(delivery, *, images, input_bytes):
    """Leave conservative headroom before sending a pointer with no new RGB."""
    usage = (delivery or {}).get('automatic_context_usage')
    if images or input_bytes > 65536 or not isinstance(usage,(tuple,list)) or len(usage)!=2:
        return False
    used, limit = usage
    return type(used) is int and type(limit) is int and 0 <= used < limit // 2


def repeat_packet(pending, prior, answer):
    statement = prior['statement']
    return {
        'source': pending['source'], 'question_instance': pending['serial'],
        'qualification': 'Same planning failure scope. If the full prior conditions are unavailable '
                         'or needed, read the exact ID before using the statement.',
        'answer': {
            **answer, 'status': 'already_delivered', 'records': [],
            'navigation': [{
                'id': statement['id'], 'revision': statement['revision'],
                'prior_policy_call_index': prior['call'],
                'view': 'navigation', 'statement_complete': False, 'complete_record': False,
                'read': {'level': 'knowledge', 'ids': [statement['id']], 'view': 'statement'},
            }, *answer.get('navigation', ())],
        },
    }
