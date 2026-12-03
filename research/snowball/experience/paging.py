"""Resume immutable experience pages at their original reader and source boundary."""

from copy import deepcopy

from ..readout import note_delivery, pack, page, size


def visible_case_revision(session, revision):
    if revision is not None:
        return revision
    if session.frozen_revision is not None:
        return session.frozen_revision
    return session.store.revision


def visible_knowledge_revision(session, revision):
    if revision is not None:
        return revision
    if session.frozen_knowledge_revision is not None:
        return session.frozen_knowledge_revision
    return session.store.db.execute(
        'SELECT COALESCE(MAX(revision),0) FROM reusable_knowledge'
    ).fetchone()[0]


def selection_scope(session, *, owner, frontier, case_at, knowledge_at, snapshot):
    """Keep the state used to mint the continuation separate from live session state."""
    from ..hybrid import scope_state

    sources = session.source_frontier() if frontier is None else frontier
    cases = visible_case_revision(session, case_at)
    knowledge = visible_knowledge_revision(session, knowledge_at)
    return deepcopy(
        {
            'owner': owner,
            'episode': session.episode,
            'profile': session.perception.name,
            'frontier': sources,
            'case_at': cases,
            'knowledge_at': knowledge,
            'snapshot': snapshot,
            'context': session.context,
            'dependencies': session.dependencies,
            'stamp': scope_state(
                session,
                frontier=sources,
                case_at=cases,
                knowledge_at=knowledge,
                snapshot=snapshot,
            ),
        }
    )


def continue_selection(
    session,
    token,
    saved_selection,
    *,
    reader_owner,
    current_scope,
    view,
    limit,
    budget_bytes,
    track_delivery,
    complete_only,
):
    """Read the next immutable records and preserve the view chosen on the first read."""
    chosen, offset = saved_selection
    scope = chosen['scope']
    if scope['owner'] != reader_owner:
        raise ValueError('Record selection belongs to another reader transaction')
    visible = current_scope()
    if any(
        visible['frontier'].get(run, -1) < through
        for run, through in scope['frontier'].items()
    ):
        raise ValueError(
            'stale_selection: original source frontier was narrowed; issue a new question'
        )
    if scope['stamp'] != visible['stamp']:
        raise ValueError(
            'stale_selection: context, dependencies or visible snapshot changed; issue a new question'
        )
    if view != 'auto' and view != chosen['requested_view']:
        raise ValueError('Record selection cannot change its requested view')

    answer = pack(
        session,
        chosen['records'],
        chosen['answer'],
        budget_bytes=budget_bytes,
        limit=limit,
        view=chosen['requested_view'],
        selection_scope=scope,
        offset=offset,
        complete_only=complete_only,
    )
    answer.pop('read_handle', None)
    ref = session.trace.event(
        'experience_query',
        {
            'question': chosen['answer'].get('question'),
            'answer': answer,
            'reader_owner': reader_owner,
            'selection_continuation': token,
            'consumer_delivery_deferred': not track_delivery,
        },
    )
    answer['read_handle'] = ref['id']
    if size(answer) > budget_bytes:
        raise ValueError('Read budget cannot fit final handle')
    if track_delivery:
        note_delivery(session, reader_owner, answer)
    return answer, []


def continue_fragment(
    session, token, *, question, budget_bytes, reader_owner, track_delivery
):
    """Read a page of one record and record only the material delivered in this page."""
    envelope = {'question': question, 'status': 'page_complete', 'records': []}
    result = page(session, token, budget_bytes - size(envelope) - 4)
    session.trace.event('experience_query', {'question': question, 'answer': result})
    answer = {'question': question, 'status': result['status'], 'records': [result]}
    if size(answer) > budget_bytes:
        raise ValueError('Read budget cannot fit continuation envelope')
    if track_delivery:
        note_delivery(session, reader_owner, answer)
    return answer, []
