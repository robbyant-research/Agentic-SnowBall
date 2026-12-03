"""Optional actor declarations bound to retained public witness replies."""

from dataclasses import replace

from ..contracts import current_contract
from ..information import model_view, text_available
from ..transport.actor_context import accepted_actor_context
from .actor_history import ALTERNATE_OBSERVATION, _eligible_sources, _original_offer
from .witness_access import TOOL, _event_payload, _event_rows, _offered_stages, _replies, _retained_offers
from .witness_readout import STAGE_VIEW, digest


BASIS = 'observed_interval_basis'
PROPOSAL_BASIS = 'proposal_observed_interval_basis'
TOOLS = ('move_eef', 'hold', 'plan_motion', 'execute_plan')
VIEWS = (STAGE_VIEW, 'body', 'rgb')
ACTOR_OBSERVATION_VIEW = 'actor_observation'
FULL_STAGE_MODES = {
    'actor_source_view_offer': 'chronological',
    'authored_case_stage_offer': 'full',
    'actor_archive_stage_offer': None,
}


def available_views(session):
    views = VIEWS if getattr(session, 'source_archive', None) is not None else ()
    if getattr(session, 'retrieve_actor_observations', False):
        views = (*views, ACTOR_OBSERVATION_VIEW)
    return views


def basis_schema(views=VIEWS):
    description = ('Optional declaration when a complete historical witness influenced a choice. '
                   'Name its exact delivered handle and view.')
    if ACTOR_OBSERVATION_VIEW in views:
        description += ' For an original_actor_observation, name its receipt and select actor_observation.'
    return {
        'type': 'object',
        'description': description,
        'properties': {
            'witness_id': {'type': 'string'},
            'view': {'type': 'string', 'enum': list(views)},
            'observed': {'type': 'string', 'minLength': 1, 'maxLength': 240},
            'changed_choice': {'type': 'boolean'},
        },
        'required': ['witness_id', 'view', 'observed', 'changed_choice'],
        'additionalProperties': False,
    }


def _rgb_delivered(packet, received, current, delivery):
    # Text can outlive the image window. Require the exact pair on this input.
    if (not delivery or received.attempt != current.attempt
            or delivery.get('native_attempt_id') != current.attempt
            or delivery.get('native_session_id') != current.session
            or delivery.get('input_sha256') != current.input_sha256):
        return False
    fields = ('observation_id', 'camera', 'sha256', 'source_episode', 'witness_id', 'witness_end')
    expected = {tuple(frame[key] for key in fields) for frame in packet['frames']}
    actual = {tuple(frame.get(key) for key in fields) for frame in delivery.get('views', [])
              if frame.get('temporal_role') == 'historical_observed_interval'}
    return bool(expected) and expected <= actual


def _observation_for_receipt(packet, witness):
    primary = packet.get('original_actor_observation')
    alternate = packet.get(ALTERNATE_OBSERVATION)
    notes = (primary, alternate.get('original_actor_observation') if isinstance(alternate, dict) else None)
    return next((note for note in notes if isinstance(note, dict) and note.get('receipt') == witness), None)


def _archived_observation_delivery(session, witness, replies, receivers):
    contract = current_contract(session)
    frontier = session.source_frontier()
    events = {ref['id']: ref for ref in _event_rows(session.trace.root, ('experience_query',))}
    for query, packet in replies:
        quote = _observation_for_receipt(packet, witness)
        handle = packet.get('read_handle')
        if query.tool != 'query_experience' or quote is None or handle not in events:
            continue
        source, original_attempt = quote['source_episode'], quote['original_attempt']
        registered = _event_payload(session.trace.root, events[handle])
        if (registered['reader_owner'] != 'policy:' + session.episode
                or model_view({**registered['answer'], 'read_handle': handle}) != packet
                or source not in _eligible_sources(session, registered['source_frontier'], source, contract)
                or source not in _eligible_sources(session, frontier, source, contract)):
            continue
        original, _ = _original_offer(session, frontier, source, witness, original_attempt)
        if {key: value for key, value in quote.items() if key != 'prior_planner_feedback'} != original:
            continue
        received = receivers[query.attempt]
        return {
            'read_attempt': query.attempt, 'read_reply_sha256': digest(packet),
            'delivery_attempt': received.attempt, 'delivery_input_sha256': received.input_sha256,
            'native_session_id': received.session, 'source_episode': source,
            'original_actor_attempt': original_attempt,
        }
    return None


def witness_delivery(session, witness, view, window, delivery):
    """Find a complete reply with the requested witness that still reaches this turn."""
    receivers = {query.attempt: receiver for query, receiver in zip(window, window[1:])}
    replies = list(_replies(window))
    if view == ACTOR_OBSERVATION_VIEW:
        if getattr(session, 'retrieve_actor_observations', False):
            return _archived_observation_delivery(session, witness, replies, receivers)
        return None
    session.source_archive.current_scope(session)
    packets = {query.attempt: packet for query, packet in replies}
    if view == STAGE_VIEW:
        if witness not in session.source_archive.index['stages']:
            return None
        offers = list(_retained_offers(session, replies))
        for kind, query, offer in reversed(offers):
            if witness in _offered_stages(kind, offer) and offer.get('mode') == FULL_STAGE_MODES[kind]:
                break
        else:
            return None
    else:
        root = session.trace.root
        reads = {}
        for ref in _event_rows(root, ('observed_interval_read',)):
            read = _event_payload(root, ref)
            reads[read['native_attempt_id']] = read
        for query, packet in replies:
            read = reads.get(query.attempt)
            if (query.tool == TOOL and packet.get('witness_id') == witness
                    and packet.get('kind') == 'observed_interval' and packet.get('view') == view
                    and packet.get('status') == 'PASS' and read and read['status'] == 'PASS'
                    and read.get('reply_sha256') == digest(packet)
                    and read['arguments'] == {k: v for k, v in query.arguments.items()
                                              if k != 'attachment_updates'}
                    and (view != 'rgb' or _rgb_delivered(packet, receivers[query.attempt], window[-1], delivery))):
                break
        else:
            return None
    received = receivers[query.attempt]
    return {
        'read_attempt': query.attempt,
        'read_reply_sha256': digest(packets[query.attempt]),
        'delivery_attempt': received.attempt,
        'delivery_input_sha256': received.input_sha256,
        'native_session_id': received.session,
    }


def record_attribution(session, basis, tool, native_attempt, delivery, *, plan_id=None):
    """Record an actor declaration without granting evidence or changing the action."""
    observation = session.current_observation['id']
    supplied = None
    if (isinstance(basis, dict) and set(basis) == {'witness_id', 'view', 'observed', 'changed_choice'}
            and isinstance(basis['witness_id'], str) and basis['view'] in available_views(session)
            and isinstance(basis['observed'], str) and basis['observed'].strip() and len(basis['observed']) <= 240
            and text_available(basis['observed']) and type(basis['changed_choice']) is bool):
        try:
            window = accepted_actor_context(session.trace.root, native_attempt)
            if (window and window[-1].tool == tool and window[-1].observation == observation
                    and window[-1].arguments.get(BASIS) == basis):
                supplied = witness_delivery(session, basis['witness_id'], basis['view'], window, delivery)
        except (KeyError, TypeError, ValueError, OSError):
            supplied = None
    identity = {'observation': observation, 'native_attempt_id': native_attempt}
    if supplied is None:
        session.trace.event('observed_interval_attribution_unverified', {**identity, 'tool': tool})
        return None
    record = session.trace.event('observed_interval_attribution', {
        **basis, **identity, 'tool': tool, 'delivery': supplied, 'plan_id': plan_id,
        'decision_input_sha256': window[-1].input_sha256,
        'qualification': 'Actor-declared use of an exact retained historical reply.',
    })
    return {**identity, 'attribution': record['id']}


def attach_plan_declarations(chunk, plan):
    """Attach dialogue evidence after cached command validation at the host boundary."""
    declarations = {key: plan[key] for key in ('decision_question_use', BASIS, PROPOSAL_BASIS)
                    if plan.get(key)}
    if not declarations:
        return chunk
    strategy = {**chunk.meta.get('execution_strategy', {}), **declarations}
    return replace(chunk, meta={**chunk.meta, 'execution_strategy': strategy})
