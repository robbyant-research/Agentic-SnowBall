"""Link one accepted API input to its public model-visible material."""

import hashlib
import json


def native_delivery(attempt, session_id, native, manifest, request, seen_questions, *,
                    view_scope='images_sent_in_this_request'):
    automatic = (request.payload.get('current_readout') or {}).get('automatic_experience')
    delivery = {
        'native_attempt_id': attempt, 'native_session_id': session_id,
        'provider_response_id': native['response_id'], 'input_sha256': request.prompt_sha256,
        'wire_sha256': native['wire_sha256'],
        'provider_response_sha256': native['provider_response_sha256'],
        'manifest_sha256': hashlib.sha256(manifest).hexdigest(),
        'views': [{k: v for k, v in row.items() if k != 'path'} for row in json.loads(manifest)],
        'views_scope': view_scope,
        'provider_compacted': 'compaction' in native['output_types'],
        'automatic_experience_sha256': hashlib.sha256(
            json.dumps(automatic, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest() if automatic is not None else None,
    }
    navigation = (request.preparation or {}).get('decision_question') or {}
    navigation_id = navigation.get('id')
    if navigation_id:
        delivery['decision_question_navigation'] = navigation_id
    if request.new_question:
        delivery['decision_question_input'] = request.new_question
    question_id = (request.question_input or navigation or {}).get('id')
    if question_id:
        delivery['decision_question_id'] = question_id
        stale = navigation_id is not None and question_id != navigation_id
        retained = request.question_input is not None and not stale and not delivery['provider_compacted']
        delivery['decision_question_retained'] = retained
        if retained:
            delivery['decision_question_state'] = 'new' if request.new_question else 'retained'
        elif stale:
            delivery['decision_question_state'] = 'stale'
        elif request.question_input or question_id in seen_questions:
            delivery['decision_question_state'] = 'lost'
        else:
            delivery['decision_question_state'] = 'navigation_only'
    return delivery
