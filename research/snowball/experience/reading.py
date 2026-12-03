"""Scoped experience reads shared by policy and memory management."""

from __future__ import annotations

import json

from .. import library
from ..readout import note_delivery, pack, size
from .paging import (
    continue_fragment,
    continue_selection,
    selection_scope,
    visible_case_revision,
    visible_knowledge_revision,
)
from .record_reads import case_records, contract_records, knowledge_records


def _validate_selectors(
    ids, case_refs, continuation, *, level, mode, domain, family, roles
):
    """Validate exact selectors before any record lookup or continuation."""
    selectors = sum(v is not None for v in (ids, case_refs, continuation))
    if selectors > 1:
        raise ValueError('Choose only one of ids, case_refs or continuation')
    if case_refs is not None and level != 'case':
        raise ValueError('case_refs requires level=case')
    if (ids is not None or case_refs is not None) and any(
        x is not None for x in (domain, family, roles)
    ):
        raise ValueError(
            'Exact record selectors cannot be combined with domain/family/roles filters'
        )
    if mode == 'browse' and selectors:
        raise ValueError('Browse and exact record selectors are separate operations')
    if ids is not None and (
        not isinstance(ids, list)
        or not 1 <= len(ids) <= 6
        or any(not isinstance(i, str) or not i for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError('Provide one to six distinct exact IDs')
    if case_refs is not None and (
        not isinstance(case_refs, list)
        or not 1 <= len(case_refs) <= 4
        or any(
            not isinstance(r, dict)
            or set(r) != {'id', 'revision'}
            or not isinstance(r['id'], str)
            or type(r['revision']) is not int
            or r['revision'] < 1
            for r in case_refs
        )
        or len({r['id'] for r in case_refs}) != len(case_refs)
    ):
        raise ValueError('Provide one to four distinct exact case ID/revision pairs')
    return (
        len(ids if ids is not None else case_refs)
        if ids is not None or case_refs is not None
        else None
    )


def read_experience(
    session,
    question=None,
    conditions=None,
    *,
    level='knowledge',
    domain=None,
    family=None,
    roles=None,
    case_refs=None,
    ids=None,
    limit=None,
    budget_bytes=6000,
    frontier=None,
    revision=None,
    knowledge_revision=None,
    view="auto",
    continuation=None,
    version_snapshot=None,
    mode="search",
    task=None,
    reader_owner=None,
    track_delivery=True,
    complete_only=False,
    source_episode=None,
    _planning_no_path_arm=None,
    _actor_case_read=False,
):
    """Read an experience layer or resume a page with the same source authorization."""
    # Automatic-query qualification is internal to the host.
    if _planning_no_path_arm is not None and (
        _planning_no_path_arm not in ('left', 'right')
        or level != 'knowledge'
        or mode != 'search'
        or any(v is not None for v in (ids, case_refs, continuation))
        or conditions is not None
    ):
        raise ValueError(
            'Planning arm scope requires a knowledge search without added retrieval conditions'
        )
    if source_episode is not None:
        if (
            not isinstance(source_episode, str)
            or not source_episode.strip()
            or source_episode != source_episode.strip()
            or len(source_episode) > 300
        ):
            raise ValueError(
                'source_episode requires one exact registered source-run ID'
            )
        if (
            level != 'knowledge'
            or mode != 'search'
            or any(v is not None for v in (ids, case_refs, continuation))
        ):
            raise ValueError(
                'source_episode is only for knowledge text search without exact selectors or continuation'
            )
    reader_owner = reader_owner or 'policy:' + session.episode
    exact_count = _validate_selectors(
        ids,
        case_refs,
        continuation,
        level=level,
        mode=mode,
        domain=domain,
        family=family,
        roles=roles,
    )
    if exact_count is not None and limit is not None and limit < exact_count:
        raise ValueError('Exact record selection cannot be truncated by limit')
    if limit is None:
        limit = exact_count or 4
    has_authored_question = question is not None
    if continuation is not None and question is None:
        question = 'Continue selected immutable record'
    if (ids is not None or case_refs is not None) and question is None:
        question = 'Read selected immutable records'
    if mode == 'browse' and (question is None or question == ''):
        question = f'Browse {domain}/{family}'
    if not isinstance(question, str) or not 0 < len(question.strip()) <= 1200:
        raise ValueError('One specific question required for search')

    def current_selection_scope():
        return selection_scope(
            session,
            owner=reader_owner,
            frontier=frontier,
            case_at=revision,
            knowledge_at=knowledge_revision,
            snapshot=version_snapshot,
        )

    if continuation is not None:
        entry = getattr(session, '_read_continuations', {}).get(continuation)
        if entry:
            from .actor_history import DEFERRED_OBSERVATION, read_deferred_observation

            if entry[0].get('view') == DEFERRED_OBSERVATION:
                if (
                    any(
                        v is not None for v in (conditions, domain, family, roles, task)
                    )
                    or view != 'auto'
                    or level not in ('knowledge', 'episode')
                ):
                    raise ValueError(
                        'Original observation continuation requires only its token'
                    )
                source_frontier = (
                    session.source_frontier() if frontier is None else frontier
                )
                answer = read_deferred_observation(
                    session,
                    entry[0],
                    frontier=source_frontier,
                    reader_owner=reader_owner,
                    question=question,
                    budget_bytes=budget_bytes,
                )
                ref = session.trace.event(
                    'experience_query',
                    {
                        'question': question,
                        'answer': answer,
                        'reader_owner': reader_owner,
                        'source_frontier': source_frontier,
                        'original_observation_continuation': continuation,
                        'consumer_delivery_deferred': not track_delivery,
                    },
                )
                answer['read_handle'] = ref['id']
                return answer, []
        if entry and entry[0].get('view') == 'record_selection':
            if any(
                v is not None
                for v in (conditions, domain, family, roles, ids, case_refs, task)
            ):
                raise ValueError(
                    'Record selection freezes its question/conditions/scope; provide only its token'
                )
            return continue_selection(
                session,
                continuation,
                entry,
                reader_owner=reader_owner,
                current_scope=current_selection_scope,
                view=view,
                limit=limit,
                budget_bytes=budget_bytes,
                track_delivery=track_delivery,
                complete_only=complete_only,
            )
        if entry and entry[0].get('view') == 'candidate_set':
            from .. import hybrid

            if any(
                v is not None
                for v in (conditions, domain, family, roles, ids, case_refs)
            ):
                raise ValueError(
                    'Candidate continuation freezes its question/conditions/scope; provide only its token'
                )
            chosen, offset = entry
            current_frontier = (
                session.source_frontier() if frontier is None else frontier
            )
            hybrid.validate_selection(
                session,
                chosen,
                owner=reader_owner,
                frontier=current_frontier,
                case_at=visible_case_revision(session, revision),
                knowledge_at=visible_knowledge_revision(session, knowledge_revision),
                snapshot=version_snapshot,
            )
            return hybrid.deliver(
                session,
                chosen,
                offset=offset,
                budget_bytes=budget_bytes,
                limit=limit,
                track_delivery=track_delivery,
            )
        return continue_fragment(
            session,
            continuation,
            question=question,
            budget_bytes=budget_bytes,
            reader_owner=reader_owner,
            track_delivery=track_delivery,
        )
    conditions = {} if conditions is None else conditions
    if not isinstance(conditions, dict) or any(
        not isinstance(v, str) for v in conditions.values()
    ):
        raise ValueError('String conditions required')
    if roles is not None and (
        not isinstance(roles, dict)
        or any(not isinstance(v, str) for v in roles.values())
    ):
        raise ValueError('String roles required')
    library.initialize(session.store)
    library.route(domain, family)
    if mode not in ('search', 'browse'):
        raise ValueError('mode must be search or browse')
    if (
        mode == 'browse'
        and level not in ('episode', 'contract')
        and (domain is None or family is None)
    ):
        raise ValueError('browse requires explicit domain and family')
    retrieval_question = '' if mode == 'browse' else question
    frontier = session.source_frontier() if frontier is None else frontier
    revision = visible_case_revision(session, revision)
    if level == 'case' and ids is not None:
        exact = []
        for identifier in ids:
            row = library.latest_case(
                session.store, identifier, revision, frontier, version_snapshot
            )
            if row is None:
                raise ValueError('Case ID not visible at this snapshot: ' + identifier)
            exact.append({'id': identifier, 'revision': row['revision']})
        case_refs = exact
    context = {**session.context, **conditions}
    if task is not None and level != 'episode':
        raise ValueError('task filter requires level=episode')
    if roles and (level not in ('case', 'knowledge') or family is None):
        raise ValueError(
            'Role filters require a knowledge/case family; inspect its role_facets first'
        )
    if level == 'contract':
        if domain is not None or family is not None or roles or conditions:
            raise ValueError(
                'Contract reads use the current public contract and explicit ids or text; no physical case filters'
            )
        records = contract_records(
            session,
            retrieval_question,
            ids=ids,
            frontier=frontier,
            mode=mode,
            limit=limit,
        )
        selected = []
        diagnostic = {'layer': 'public_contract'}
    elif level == 'episode':
        if domain is not None or family is not None or roles or conditions:
            raise ValueError(
                'Episode candidates use exact task/ids or a text question, not physical case filters'
            )
        from ..episodes import read
        from ..contracts import current_contract

        records = read(
            session.store,
            task=task,
            question='' if ids is not None or mode == 'browse' else retrieval_question,
            ids=ids,
            frontier=frontier,
            limit=limit,
            dependencies=session.dependencies,
            contract_id=current_contract(session),
            process_only=ids is None,
            include_model_assessment=view == 'detail',
        )
        selected = []
        diagnostic = {'layer': 'episode_candidate'}
    elif level == 'knowledge':
        if ids is None and mode == 'search':
            if view == 'detail':
                raise ValueError(
                    'Knowledge search delivers statements; use an exact ID or record continuation for detail'
                )
            from .. import hybrid

            chosen = hybrid.selection(
                session,
                retrieval_question,
                conditions,
                context=context,
                frontier=frontier,
                case_at=revision,
                knowledge_at=visible_knowledge_revision(session, knowledge_revision),
                snapshot=version_snapshot,
                domain=domain,
                family=family,
                roles=roles,
                owner=reader_owner,
                **(
                    {'planning_no_path_arm': _planning_no_path_arm}
                    if _planning_no_path_arm is not None
                    else {}
                ),
                **(
                    {'source_episode': source_episode}
                    if source_episode is not None
                    else {}
                ),
            )
            return hybrid.deliver(
                session,
                chosen,
                offset=0,
                budget_bytes=budget_bytes,
                limit=limit,
                track_delivery=track_delivery,
            )
        records = knowledge_records(
            session,
            retrieval_question,
            context=context,
            domain=domain,
            family=family,
            roles=roles,
            ids=ids,
            limit=limit,
            knowledge_revision=knowledge_revision,
            revision=revision,
            frontier=frontier,
            version_snapshot=version_snapshot,
            view=view,
        )
        selected = []
        diagnostic = {'layer': 'knowledge'}
    elif level == 'case':
        if roles:
            nav = library.navigation(
                session.store,
                domain=domain,
                family=family,
                at=revision,
                frontier=frontier,
                requested_roles=roles,
            )
            invalid = []
            for key, value in roles.items():
                facet = nav['role_facets'].get(key)
                if facet is None:
                    invalid.append(
                        {'key': key, 'value': value, 'reason': 'unknown_role_key'}
                    )
                elif value not in {v['value'] for v in facet['values']}:
                    invalid.append(
                        {'key': key, 'value': value, 'reason': 'unknown_role_value'}
                    )
            if invalid:
                answer = {
                    'question': question,
                    'level': 'case',
                    'status': 'invalid_navigation',
                    'records': [],
                    'more_available': False,
                    'invalid_filters': invalid,
                    'navigation': nav,
                    'interpretation': 'Filters were not applied. Select actual navigation values; no filter was dropped and lexical search was not attempted.',
                }
                ref = session.trace.event(
                    'experience_query',
                    {
                        'question': question,
                        'conditions': conditions,
                        'source_frontier': frontier,
                        'readout': {'retrieval_mode': 'invalid_navigation'},
                        'answer': answer,
                    },
                )
                answer['read_handle'] = ref['id']
                return answer, []
        records, selected, diagnostic = case_records(
            session,
            retrieval_question,
            context=context,
            domain=domain,
            family=family,
            roles=roles,
            case_refs=case_refs,
            limit=limit,
            revision=revision,
            frontier=frontier,
            version_snapshot=version_snapshot,
            mode=mode,
        )
    else:
        raise ValueError('Read level must be knowledge or case')
    if ids is not None or case_refs is not None:
        visible = {(r['id'], r['revision']) for r in records}
        missing = (
            [
                identifier
                for identifier in ids
                if not any(i == identifier for i, v in visible)
            ]
            if level in ('knowledge', 'episode', 'contract')
            else [
                ref for ref in case_refs if (ref['id'], ref['revision']) not in visible
            ]
        )
        if missing:
            raise ValueError(
                'Exact selectors not visible at this snapshot: ' + json.dumps(missing)
            )
    answer = {
        'question': question,
        'level': level,
        'scope': {
            'domain': domain,
            'family': family,
            'roles': roles or {},
            'mode': mode,
        },
        'records': [],
        'more_available': False,
        'interpretation': 'Candidate historical material, not a certified answer. Check object, action and IF scope; revise query scope if mismatched. Current observations take precedence.',
    }
    if mode == 'browse':
        answer[
            'interpretation'
        ] = 'Explicit category listing, not an answer to a physical question. Check conditions and qualifiers before use.'
    if not records and level == 'case':
        answer['reason'] = diagnostic['retrieval_mode']
    # Reserve the actual handle field in the same serialized envelope that is fitted.
    answer['read_handle'] = session.episode + ':e' + '9' * 20
    if level == 'case':
        answer[
            'navigation_available'
        ] = True  # reserve any final navigation fallback before packing
    answer = pack(
        session,
        records,
        answer,
        budget_bytes=budget_bytes,
        limit=limit,
        view=view,
        selection_scope=current_selection_scope(),
        complete_only=complete_only,
    )
    complete = {c['id'] for c in answer['records'] if c.get('complete_record')}
    delivered = [item for item in selected if item['id'] in complete]
    if not answer['records'] or (level == 'case' and family is not None):
        nav = library.navigation(
            session.store,
            domain=domain,
            family=family,
            at=revision,
            frontier=frontier,
            requested_roles=roles,
        )
        proposed = {**answer, 'navigation': nav}
        proposed.pop('navigation_available', None)
        if size(proposed) <= budget_bytes:
            answer = proposed
    exact_episode = (
        level == 'episode' and exact_count == 1 and answer['status'] == 'records_found'
    )
    empty_case = (
        _actor_case_read
        and level == 'case'
        and mode == 'search'
        and exact_count is None
        and not conditions
        and all(value is None for value in (domain, family, roles))
        and view in ('auto', 'statement')
        and getattr(session, 'source_archive', None) is None
        and answer['status'] == 'no_match'
        and not answer['more_available']
    )
    if (
        getattr(session, 'retrieve_actor_observations', False)
        and has_authored_question
        and reader_owner == 'policy:' + session.episode
        and (exact_episode or empty_case)
    ):
        from .actor_history import add_original_observation

        answer = add_original_observation(
            session,
            answer,
            question,
            budget_bytes=budget_bytes,
            frontier=frontier,
            source_episode=ids[0] if exact_episode else None,
            compact_navigation=empty_case,
            include_alternate=empty_case
            and getattr(session, 'case_alternate_observation', False),
        )
    if size(answer) > budget_bytes:
        raise ValueError(
            'Read budget cannot fit final navigation envelope; narrow the selection'
        )
    del answer['read_handle']
    ref = session.trace.event(
        'experience_query',
        {
            'question': question,
            'conditions': conditions,
            'source_frontier': frontier,
            'readout': diagnostic,
            'answer': answer,
            'reader_owner': reader_owner,
            'consumer_delivery_deferred': not track_delivery,
        },
    )
    answer['read_handle'] = ref['id']
    if size(answer) > budget_bytes:
        raise ValueError('Read budget cannot fit final handle')
    if track_delivery:
        note_delivery(session, reader_owner, answer)
    return answer, delivered
