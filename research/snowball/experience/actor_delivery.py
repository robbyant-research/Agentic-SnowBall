"""Schedule automatic retrieval and record what reaches the native actor."""
from __future__ import annotations

import hashlib
import json
import re
import time

from ..automatic_delivery import (
    last_planning_candidate,
    planning_scope,
    repeat_packet,
    statement_identity,
)
from ..information import model_view


_KNOWLEDGE_REQUEST = re.compile(r'(?:^|[.!?]\s+)Retrieve[ \t]+(n[0-9a-f]{15})\.?\s*\Z')


def queue_next_experience(session, question, *, wait_for_motion):
    if question is None:
        return
    session._auto_serial += 1
    session._auto_pending = {
        'question': question,
        'source': 'actor_next_question',
        'serial': session._auto_serial,
        'previous_receipt': session.last_receipt['id'] if session.last_receipt else None,
        'wait_for_motion': wait_for_motion,
    }


def automatic_experience(session, *, read_experience):
    """One next-decision answer, outside stable instructions; no model call."""
    anomaly = None
    receipt = session.last_receipt
    if receipt and receipt['data'].get('tracking', {}).get('status') in (
        'interrupted',
        'unreached',
        'unknown',
    ):
        anomaly = (
            receipt['id'],
            'development_software_probe'
            if receipt['data']['tracking'].get('intervention')
            else 'body_tracking_' + receipt['data']['tracking']['status'],
        )
    planning = getattr(session, 'last_planning_result', None)
    planning_data = planning.get('data') if isinstance(planning, dict) else None
    if (
        isinstance(planning_data, dict)
        and isinstance(planning_data.get('status'), str)
        and planning_data['status'] not in ('Success', '')
        and isinstance(planning.get('id'), str)
        and planning['id']
        and type(planning.get('sequence')) is int
        and planning['sequence'] > 0
    ):
        if receipt is None or planning['sequence'] > receipt['sequence']:
            anomaly = (planning['id'], 'planning_no_path')
    if anomaly and anomaly[0] not in session._auto_seen_anomalies:
        session._auto_seen_anomalies.add(anomaly[0])
        session._auto_serial += 1
        session._auto_pending = {
            'question': (
                'Planner returned no path; no action executed. What pose-request changes or replanning from measured state were tried, which succeeded or failed, and what entry/configuration limits remain?'
                if anomaly[1] == 'planning_no_path'
                else 'Goal: '
                + session.task_instruction
                + '\nPublic response: '
                + anomaly[1]
                + '. What measured-state recovery qualifications and observation boundaries apply?'
            ),
            'source': anomaly[1],
            'serial': session._auto_serial,
            'wait_for_motion': False,
        }
        if anomaly[1] == 'planning_no_path':
            session._auto_pending['planning_result_ref'] = planning['id']
            arm = planning_data.get('arm')
            if arm in ('left', 'right'):
                session._auto_pending['conditions'] = {'arm': arm}
    pending = session._auto_pending
    if pending is not None:
        current = receipt['id'] if receipt else None
        if pending.get('wait_for_motion') and current == pending['previous_receipt']:
            pending = None
    if pending is not None:
        from ..readout import size

        session._auto_pending = None
        session._auto_repeat = None
        envelope = {
            'source': pending['source'],
            'question_instance': pending['serial'],
            'qualification': 'Automatic historical query answer for this next decision only. Full conditions and unknowns remain; rank and delivery do not establish current applicability or physical support.',
            'answer': None,
        }
        budget = 6144 - (size(envelope) - size(None))
        started = time.perf_counter()
        scope = None
        if pending['source'] == 'planning_no_path':
            versions = (
                session.store.revision,
                session.store.db.execute(
                    'SELECT COALESCE(MAX(revision),0) FROM reusable_knowledge'
                ).fetchone()[0],
                session.frozen_revision,
                session.frozen_knowledge_revision,
                session.manager.version if session.manager is not None else None,
                session.dependencies,
            )
            scope = planning_scope(
                planning_data,
                session.current_observation['id'] if session.current_observation else None,
                receipt['id'] if receipt else None,
                session._automatic_observations,
                session.context,
                session.attachment,
                versions,
            )
        prior = last_planning_candidate(
            pending, scope, session._auto_planning_delivery, session._auto_native_delivery
        )
        requested_id = None
        if pending['source'] == 'actor_next_question' and getattr(session, 'exact_next_knowledge', False):
            selection = _KNOWLEDGE_REQUEST.search(pending['question'])
            if selection:
                requested_id = selection[1]
        try:
            query_options = {}
            if requested_id is not None:
                query_options['ids'] = [requested_id]
            elif pending['source'] == 'planning_no_path' and pending.get('conditions'):
                # Keep the base retrieval inputs unchanged; the failed arm
                # scopes bounded candidate assembly and the public audit only.
                query_options = {'_planning_no_path_arm': pending['conditions']['arm']}
            answer, _ = read_experience(
                session,
                question=pending['question'],
                level='knowledge',
                view='statement',
                limit=1,
                budget_bytes=budget,
                reader_owner='policy:' + session.episode,
                track_delivery=False,
                **query_options,
            )
        except Exception as error:
            answer = {'status': 'unavailable', 'records': [], 'reason_type': type(error).__name__}
        envelope['answer'] = answer
        if (requested_id is None and getattr(session, 'retrieve_actor_observations', False)
                and pending['source'] == 'actor_next_question'
                and answer.get('status') in ('records_found', 'no_match')):
            from .actor_history import add_original_observation, observation_navigation_fits

            if not answer.get('more_available') or observation_navigation_fits(envelope, 6144, compact=True):
                envelope = add_original_observation(
                    session, envelope, pending['question'], budget_bytes=6144,
                    frontier=session.source_frontier(), compact_navigation=True,
                )
        identity = statement_identity(answer) if scope else None
        if not session._auto_repeats_disabled and prior and prior['statement'] == identity:
            pointer = repeat_packet(pending, prior, answer)
            if size(pointer) < size(envelope) <= 6144:
                audit = {
                    'question_instance': pending['serial'],
                    'planning_result_ref': pending['planning_result_ref'],
                    'prior_policy_call_index': prior['call'],
                    'prior_native_attempt_id': prior['attempt'],
                    'native_context_window': prior['window'],
                    'prior_input_sha256': prior['input'],
                    'scope_sha256': scope,
                    'statement': identity,
                    'read_handle': answer.get('read_handle'),
                    'full_bytes': size(envelope),
                    'pointer_bytes': size(pointer),
                }
                session._auto_repeat = {
                    'full': model_view(envelope),
                    'pointer': model_view(pointer),
                    'audit': audit,
                    'delivery': session._auto_native_delivery,
                }
        if size(envelope) > 6144:
            session.trace.event(
                'automatic_experience_overflow',
                {
                    'question_instance': pending['serial'],
                    'measured_bytes': size(envelope),
                    'limit_bytes': 6144,
                },
            )
            envelope['answer'] = {
                'status': 'unavailable',
                'records': [],
                'reason_type': 'complete_envelope_overflow',
            }
        session._auto_packet = envelope
        session._auto_packet_scope = scope
        session.trace.event(
            'automatic_experience_query',
            {
                'source': pending['source'],
                'question': pending['question'],
                'question_instance': pending['serial'],
                **({'requested_knowledge_id': requested_id} if requested_id else {}),
                **({k: pending[k] for k in ('planning_result_ref', 'conditions') if k in pending}),
                'read_handle': envelope['answer'].get('read_handle'),
                'host_wall_seconds': time.perf_counter() - started,
                'serialized_bytes': size(envelope),
                'complete_statements': [
                    (x['id'], x['revision'])
                    for x in envelope['answer'].get('records', [])
                    if x.get('statement_complete')
                ],
                'qualification': 'No model call, raw-source read permission, applicability certificate or physical action.',
            },
        )
    result = {}
    if session._auto_packet is not None:
        result['automatic_experience'] = session._auto_packet
    if session._auto_last is not None:
        result['automatic_experience_navigation'] = session._auto_last
    return result


def note_automatic_delivery(session, *, policy_call_index, native_attempt_id, delivery=None):
    session._auto_native_delivery = delivery
    packet = session._auto_packet
    if packet is None:
        return
    repeat = (delivery or {}).get('automatic_experience_repeat')
    if repeat is not None and session._auto_repeat is not None:
        packet = session._auto_repeat['pointer']
    digest = hashlib.sha256(
        json.dumps(packet, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    if (
        not delivery
        or delivery.get('native_attempt_id') != native_attempt_id
        or delivery.get('automatic_experience_sha256') != digest
    ):
        session.trace.event(
            'automatic_experience_delivery_unconfirmed',
            {
                'question_instance': packet['question_instance'],
                'native_attempt_id': native_attempt_id,
                'qualification': 'Pending packet not bound to a successful native input; no read permission granted.',
            },
        )
        return
    from ..readout import note_delivery

    answer = packet['answer']
    note_delivery(session, 'policy:' + session.episode, answer)
    if repeat is not None:
        session.trace.event(
            'automatic_experience_repeat',
            {
                **repeat,
                'policy_call_index': policy_call_index,
                'native_attempt_id': native_attempt_id,
            },
        )
        if not repeat['prior_input_still_in_native_window']:
            session._auto_repeats_disabled = True
    identity = statement_identity(answer) if session._auto_packet_scope is not None else None
    native_input = delivery.get('input_sha256')
    if identity and native_input and native_input == delivery.get('automatic_statement_in_context'):
        session._auto_planning_delivery = {
            'statement': identity,
            'scope': session._auto_packet_scope,
            'call': policy_call_index,
            'attempt': native_attempt_id,
            'input': native_input,
            'session': delivery['native_session_id'],
            'window': delivery['automatic_context_window'],
        }
    refs = [
        {
            'id': r['id'],
            'revision': r['revision'],
            'default_eligible_at_delivery': r.get('default_eligible'),
        }
        for r in answer.get('records', [])
        if r.get('statement_complete')
    ]
    if answer.get('status') != 'already_delivered':
        session._auto_last = {
            'question_instance': packet['question_instance'],
            'statement_refs': refs,
            'navigation_only': True,
            'statement_complete': False,
            'policy_call_index': policy_call_index,
            'qualification': 'Delivery pointer, not current text or a retention/read certificate. Query again for full freshly qualified statements.',
        }
    original = packet.get('original_actor_observation')
    navigation = packet.get('original_actor_observation_continuation')
    continuation = packet.get('checked_continuation')
    session.trace.event(
        'automatic_experience_delivery',
        {
            'question_instance': packet['question_instance'],
            'source': packet['source'],
            'statement_refs': refs,
            'policy_call_index': policy_call_index,
            'native_attempt_id': native_attempt_id,
            **({'original_actor_observation': {
                'source_episode': original['source_episode'],
                'receipt': original['receipt'],
                'original_attempt': original['original_attempt'],
                'native_input_sha256': native_input,
            }} if original else {}),
            **({'original_actor_observation_navigation': {
                'continuation_sha256': hashlib.sha256(navigation.encode()).hexdigest(),
                'native_input_sha256': native_input,
            }} if navigation else {}),
            **({'continuation_rows': len(continuation['motions'])} if continuation else {}),
            'qualification': 'Full answer was in this public input; no comprehension or causal benefit certificate.',
        },
    )
    session._auto_packet = None
    session._auto_packet_scope = None
    session._auto_repeat = None
