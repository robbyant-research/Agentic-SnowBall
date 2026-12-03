"""Authorize historical actor reads through exact replies retained by that actor."""
from __future__ import annotations

import json
from pathlib import Path

from ..episodes import read as read_episodes
from ..information import model_view
from ..knowledge import function
from ..readout import size
from ..retrieval import content_terms, sufficient_overlap
from ..snapshots import sha256_file
from ..transport.actor_context import accepted_actor_context
from .source_archive import public_record
from .witness_readout import (
    PAGE_BYTES, SOURCE_VIEW, STAGE_VIEW, digest, interval_detail, observation_page,
    stage_detail, stage_pointer,
)


TOOL = 'view_observed_interval'
CASE_FIELD = 'original_actor_stages'
OFFER_KINDS = ('actor_source_view_offer', 'authored_case_stage_offer', 'actor_archive_stage_offer')


def tool():
    return function(
        TOOL,
        'Read an exact received historical handle. A stage read returns the original actor statement and its receipt '
        'handles. Read a receipt or a delivered single-receipt stage for measured body state or source camera RGB. '
        'Choose source_observations with a selected archive episode ID, or its unambiguous first or last '
        'receipt from a retained exact episode reply. Continue with the returned next_after_stage as after_stage. '
        'Historical material is read-only. Check current public observations for applicability.',
        {'witness_id': {'type': 'string'}, 'view': {'type': 'string', 'enum': [STAGE_VIEW, 'body', 'rgb', SOURCE_VIEW]},
         'cameras': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1, 'maxItems': 3, 'uniqueItems': True},
         'after_stage': {'type': 'string'}},
        ['witness_id', 'view'],
    )


def _context(session, attempt, tool_name, arguments):
    session.source_archive.current_scope(session)
    window = accepted_actor_context(session.trace.root, attempt)
    if not window:
        raise ValueError('The native actor input is unverified')
    current = window[-1]
    exact = {key: value for key, value in current.arguments.items() if key != 'attachment_updates'}
    if tool_name == 'query_experience':
        exact = {'view': 'statement', **exact}
    if current.attempt != attempt or current.tool != tool_name or exact != arguments:
        raise ValueError('The requested archive read differs from the accepted native tool')
    spec = public_record(session.store, session.task_specification, 'task_specification', session.episode)
    goal = 'Goal: ' + spec['instruction']
    if spec.get('public_recipe') is not None:
        goal += '\n\nTASK RECIPE:\n' + spec['public_recipe'].rstrip()
    if not any(part.get('role') == 'user' and part.get('content') == goal
               for turn in window for part in turn.conversation):
        raise ValueError('The exact public goal is outside the retained native context')
    return window


def _event_rows(root, kinds):
    rows = []
    with (root/'events.jsonl').open() as stream:
        for line in stream:
            ref = json.loads(line)
            if ref['visibility'] == 'policy' and ref['kind'] in kinds:
                rows.append(ref)
    return rows


def _event_payload(root, ref):
    path = Path(ref['path']).resolve()
    if (path.parent != (root/'events').resolve() or ref['id'] != f'{root.name}:{path.stem}'
            or sha256_file(path) != ref['sha256']):
        raise ValueError('The registered public reply changed')
    event = json.loads(path.read_bytes())
    if any(event[key] != ref[key] for key in ('id', 'sequence', 'kind', 'visibility')):
        raise ValueError('The registered public reply has a different identity')
    return event['payload']


def _replies(window):
    for query, receiver in reversed(list(zip(window, window[1:]))):
        parts = [part['content'] for part in receiver.conversation
                 if part.get('role') == 'tool' and part.get('tool_call_id') == query.attempt]
        if len(parts) != 1:
            continue
        raw = parts[0]
        if isinstance(raw, list) and raw and raw[0].get('type') == 'text':
            raw = raw[0]['text']
        if not isinstance(raw, str):
            continue
        try:
            payload = json.loads(raw)
        except ValueError:
            continue
        if isinstance(payload, dict):
            yield query, payload


def _episode_ranges(session, replies, witness):
    bank = session.source_archive.index
    source = bank['members'][witness]['source']
    root = session.trace.root
    events = {ref['id']: ref for ref in _event_rows(root, ('experience_query',))}
    for query, answer in replies:
        if (query.tool != 'query_experience' or query.arguments.get('level') != 'episode'
                or query.arguments.get('ids') != [source] or answer.get('status') != 'records_found'
                or answer.get('level') != 'episode' or len(answer.get('records', [])) != 1):
            continue
        record = answer['records'][0]
        if (record.get('id') != source or record.get('task') != bank['task']
                or record.get('contract_id') != bank['contract'] or record.get('different_public_contract') is not False
                or record.get('statement_complete') is not True):
            continue
        ranges = tuple(dict.fromkeys((stage['first_receipt'], stage['last_receipt'])
                                     for stage in record['stages']
                                     if witness in (stage['first_receipt'], stage['last_receipt'])))
        if not ranges or answer.get('read_handle') not in events:
            continue
        ref = events[answer['read_handle']]
        registered = _event_payload(root, ref)
        if (registered['reader_owner'] != f'policy:{session.episode}'
                or model_view({**registered['answer'], 'read_handle': ref['id']}) != answer):
            raise ValueError('The retained episode answer differs from the registered public reply')
        frontier = registered['source_frontier'][source]
        yield source, frontier, ranges


def _retained_offers(session, replies):
    root = session.trace.root
    candidates = {row.attempt: (row, answer) for row, answer in replies
                  if row.tool == TOOL or (row.tool == 'query_experience' and CASE_FIELD in answer)}
    for ref in _event_rows(root, OFFER_KINDS):
        offer = _event_payload(root, ref)
        attempt = offer.get('query_attempt')
        if attempt not in candidates:
            continue
        query, packet = candidates[attempt]
        if offer.get('native_session_id') != query.session or offer.get('query_input_sha256') != query.input_sha256:
            continue
        kind = ref['kind']
        if kind == 'actor_source_view_offer':
            entries = packet.get('entries', ())
            ids = [row['stage'] for row in entries]
            bound_ids = offer.get('stage_ids', list(offer.get('packet_hashes', {})))
            accepted = (query.tool == TOOL and offer.get('source_page_sha256') == digest(packet)
                        and offer.get('mode') == packet.get('mode') and ids == bound_ids)
            receipts = _source_page_receipts(session.source_archive.index, packet) if accepted else ()
            offer = {**offer, 'stage_ids': ids, 'named_receipts': receipts}
        elif kind == 'authored_case_stage_offer':
            body = packet.get(CASE_FIELD, {})
            accepted = (query.tool == 'query_experience' and offer.get('case_read_handle') == packet.get('read_handle')
                        and offer.get('mode') == body.get('mode')
                        and offer.get('packet_hashes') == {entry['witness_id']: digest(entry) for entry in body['stages']})
        else:
            accepted = query.tool == TOOL and offer.get('stage_packet_sha256') == digest(packet)
        if accepted:
            yield kind, query, offer


def _source_page_receipts(bank, packet):
    """Use only receipt handles explicitly present in the exact delivered page."""
    receipts = []
    for entry in packet['entries']:
        stage = bank['stages'][entry['stage']]
        reference = stage['first_receipt']
        if (stage['source'] != packet['source'] or stage['members'] != [reference]
                or entry['receipt'] not in (reference, reference.rsplit(':', 1)[-1])):
            raise ValueError('A delivered source page has a different measured receipt')
        receipts.append(reference)
    return tuple(receipts)


def _resolve_receipt(bank, identifier, offers):
    if identifier in bank['members']:
        return identifier
    stage = bank['stages'].get(identifier)
    if (stage is not None and len(stage['members']) == 1
            and any(identifier in _offered_stages(kind, offer) for kind, _, offer in offers)):
        return stage['members'][0]
    raise ValueError('The exact prior witness request could not be verified.')


def _grants_receipt(bank, identifier, kind, offer):
    if kind == 'actor_source_view_offer':
        return identifier in offer['named_receipts']
    return offer.get('mode') not in ('directory', 'pointer') and any(
        identifier in bank['stages'][key]['members'] for key in _offered_stages(kind, offer)
    )


def read_granted_interval(session, identifier, view, cameras, replies, offers):
    """Read a receipt authorized by verified source offers or the retained episode reply."""
    archive = session.source_archive
    bank = archive.index
    identifier = _resolve_receipt(bank, identifier, offers)
    frontier = session.source_frontier()
    if not any(_grants_receipt(bank, identifier, kind, offer) for kind, _, offer in offers):
        match = next(_episode_ranges(session, replies, identifier), None)
        if match is None:
            raise ValueError('Read an exact receipt retained in this native context')
        source, limit, _ = match
        frontier[source] = min(frontier[source], limit)
    return interval_detail(archive, session.store, identifier, view, cameras, frontier)


def _page(session, identifier, cursor, replies, offers):
    archive = session.source_archive
    frontier = session.source_frontier()
    bank = archive.index
    source, bounds = identifier, None
    if identifier in bank['members']:
        match = next((row for row in _episode_ranges(session, replies, identifier) if len(row[2]) == 1), None)
        if match is None:
            raise ValueError('Select one exact retained stage boundary from an episode reply')
        source, limit, ((first, last),) = match
        frontier[source] = min(frontier[source], limit)
        bounds = {'first_receipt': first, 'last_receipt': last}
    if cursor is not None and not any(
            kind == 'actor_source_view_offer' and offer.get('next_after_stage') == cursor
            and query.arguments.get('witness_id') == identifier for kind, query, offer in offers):
        raise ValueError('The source page cursor was not delivered in this context')
    if source not in bank['unamended_sources']:
        raise ValueError('The selected source episode is outside the registered archive')
    registered = read_episodes(
        session.store, task=bank['task'], ids=[source], frontier=session.source_frontier(),
        limit=1, exclude_run=session.episode, dependencies=session.dependencies, contract_id=bank['contract'],
    )
    if len(registered) != 1 or registered[0]['id'] != source or registered[0]['different_public_contract'] is not False:
        raise ValueError('The selected source episode is outside the current public task')
    page = observation_page(archive, source, cursor, bounds=bounds, frontier=frontier)
    for entry in page['entries']:
        stage_detail(archive, session.store, entry['stage'], frontier)
    return page


def _read(session, arguments, attempt):
    archive = session.source_archive
    identifier, view = arguments['witness_id'], arguments['view']
    cursor, cameras = arguments.get('after_stage'), arguments.get('cameras')
    if (not isinstance(identifier, str) or not identifier or view not in (SOURCE_VIEW, STAGE_VIEW, 'body', 'rgb')
            or set(arguments) - {'witness_id', 'view', 'cameras', 'after_stage'}
            or ('after_stage' in arguments and (not isinstance(cursor, str) or view not in (SOURCE_VIEW, STAGE_VIEW)))
            or ('cameras' in arguments and view != 'rgb')
            or (view == 'rgb' and (not isinstance(cameras, list) or not 1 <= len(cameras) <= 3
                or any(not isinstance(camera, str) for camera in cameras) or len(set(cameras)) != len(cameras)))):
        raise ValueError('Select an exact historical handle and a supported view')
    window = _context(session, attempt, TOOL, arguments)
    current = window[-1]
    replies = list(_replies(window))
    offers = list(_retained_offers(session, replies))
    identity = {'query_attempt': attempt, 'native_session_id': current.session,
                'query_input_sha256': current.input_sha256}
    bank = archive.index
    if view == SOURCE_VIEW or view == STAGE_VIEW and identifier in bank['members']:
        packet = _page(session, identifier, cursor, replies, offers)
        session.trace.event('actor_source_view_offer', {**identity, 'source': packet['source'],
                            'source_page_sha256': digest(packet), 'mode': packet['mode'],
                            'next_after_stage': packet['next_after_stage'],
                            'stage_ids': [row['stage'] for row in packet['entries']]})
        return packet, []
    if view == STAGE_VIEW:
        if cursor is not None or identifier not in bank['stages'] or not any(
                identifier in _offered_stages(kind, offer) for kind, _, offer in offers):
            raise ValueError('The original stage was not delivered in this context')
        packet = stage_detail(archive, session.store, identifier, session.source_frontier())
        session.trace.event('actor_archive_stage_offer', {**identity, 'stage_id': identifier,
                            'stage_packet_sha256': digest(packet)})
        return packet, []
    return read_granted_interval(session, identifier, view, cameras, replies, offers)


def _offered_stages(kind, offer):
    if kind == 'actor_source_view_offer':
        return offer['stage_ids']
    if kind == 'authored_case_stage_offer':
        return offer['packet_hashes']
    return [offer['stage_id']]


def read_tool(session, arguments, attempt):
    try:
        result, parts = _read(session, arguments, attempt)
    except (KeyError, TypeError, ValueError, OSError) as error:
        result, parts = {'status': 'NEEDS_WORK', 'reason_type': type(error).__name__,
                         'reason': 'The exact prior witness request could not be verified.',
                         'executed_actions': 0}, []
    timing = getattr(session, 'witness_timing', None)
    if timing is not None:
        result, parts = timing.read(result, parts, attempt=attempt, used=session.budget.view()['used'],
                                    observation=session.current_observation['id'])
    session.trace.event('observed_interval_read', {'native_attempt_id': attempt, 'arguments': arguments,
                        'status': result['status'], 'witness': result.get('witness'), 'frames': result.get('frames', []),
                        'reply_sha256': digest(model_view(result))})
    return [{'type': 'text', 'text': json.dumps(result, ensure_ascii=False)}, *parts]


def augment_case_read(session, query, answer, attempt):
    archive = session.source_archive
    if (archive.case_stages == 'off' or answer.get('level') != 'case' or answer.get('status') != 'no_match'
            or answer.get('records') != [] or answer.get('more_available') is not False
            or answer.get('unread_records') or not isinstance(answer.get('read_handle'), str)
            or any(answer.get(key) for key in ('candidate_continuation', 'selection_continuation', 'continuation'))
            or set(query) - {'level', 'question', 'view', 'limit', 'budget_bytes'}
            or not isinstance(query.get('question'), str)):
        return answer
    try:
        current = _context(session, attempt, 'query_experience', query)[-1]
        bank = archive.index
        terms = set(content_terms(query['question']))
        excluded = set(bank.get('query_excluded_stage_ids', []))
        documents = {}
        for key, stage in bank['stages'].items():
            text = json.dumps(stage['authored_statement'], ensure_ascii=False, sort_keys=True)
            if key not in excluded and terms and sufficient_overlap(terms, text):
                documents[key] = text
        if not documents:
            return answer
        maximum = min(3, query.get('limit', 3))
        limit = min(PAGE_BYTES, query.get('budget_bytes', PAGE_BYTES))
        order, _ = session.get_retrieval_index().rank(
            query['question'], documents, schema='public-actor-stage-v1', limit=maximum,
        )
        payload = {'kind': 'original_actor_stage_evidence', 'mode': 'full', 'stages': [],
                   'qualification': 'Original historical stages with source and receipt identities. '
                                    'Current applicability depends on the present public evidence.'}
        frontier = session.source_frontier()
        for key in order:
            packet = stage_detail(archive, session.store, key, frontier)
            candidate = {**payload, 'stages': [*payload['stages'], packet]}
            if size({**answer, CASE_FIELD: candidate}) <= limit:
                payload = candidate
        if not payload['stages']:
            return answer
        if archive.case_stages == 'pointer':
            payload.update(mode='pointer', stages=[stage_pointer(archive, packet['witness_id']) for packet in payload['stages']])
        session.trace.event('authored_case_stage_offer', {
            'query_attempt': attempt, 'native_session_id': current.session,
            'query_input_sha256': current.input_sha256, 'case_read_handle': answer['read_handle'],
            'mode': payload['mode'], 'packet_hashes': {packet['witness_id']: digest(packet) for packet in payload['stages']},
        })
        return {**answer, CASE_FIELD: payload}
    except (KeyError, TypeError, ValueError, OSError) as error:
        session.trace.event('authored_case_stage_offer', {'query_attempt': attempt, 'status': 'source_unavailable',
                            'error_type': type(error).__name__})
        return answer
