"""Read original records into qualified case, knowledge, and contract views."""

import json

from .. import library


def conditional_card(item, store, dependencies):
    """Project a case revision and its applicability at the current read scope."""
    qualification = item['qualification']
    nav = store.db.execute(
        'SELECT domain,family,roles FROM case_navigation WHERE revision=?',
        (item['revision'],),
    ).fetchone()
    provenance = store.provenance_at(item['revision'])
    return {
        'id': item['id'],
        'revision': item['revision'],
        'layer': 'case',
        'domain': nav['domain'],
        'family': nav['family'],
        'roles': json.loads(nav['roles']),
        'status': item['status'],
        'dependencies': item['dependencies'],
        'source_episodes': item['grounding']['source_episodes'],
        'text': item['text'],
        'conditions': item['conditions'],
        'strength': item['epistemic'],
        'applicability': {
            **{
                k: qualification.get(k)
                for k in (
                    'category',
                    'metric_qualification',
                    'unknown_conditions',
                    'different_conditions',
                    'different_descriptions',
                    'changed_derivation_contracts',
                    'body_and_binding_comparison',
                    'geometry_equivalence',
                    'current_fact',
                    'source_interpretation_revised',
                )
            },
            'changed_dependencies': [
                k
                for k, v in item['dependencies'].items()
                if not library.unknown_value(v)
                and not library.unknown_value(dependencies.get(k))
                and dependencies[k] != v
            ],
            'unknown_dependencies': [
                k
                for k, v in item['dependencies'].items()
                if library.unknown_value(v)
                or library.unknown_value(dependencies.get(k))
            ],
        },
        'review': item.get('review', {}).get('reason'),
        'counterexamples': [
            {k: r.get(k) for k in ('revision', 'text', 'conditions', 'evidence')}
            for r in provenance['counterexamples']
        ],
        'drill_down': {
            'evidence': item['evidence'],
            'qualification': 'Historical source references, not newly read pixels',
        },
    }


def contract_records(session, retrieval_question, *, ids, frontier, mode, limit):
    """Return explicit amendments or a directory at the authorized source frontier."""
    from ..contracts import amendment_cards
    from ..retrieval import content_terms

    terms = set(content_terms(retrieval_question)) if ids is None else set()
    records = [
        c
        for c in amendment_cards(session, frontier)
        if (ids is None or c['id'] in ids)
        and (not terms or terms & set(content_terms(c['question'] + ' ' + c['answer'])))
    ]
    if ids is not None:
        records.sort(key=lambda c: ids.index(c['id']))
    if mode == 'browse':
        from ..contracts import current_contract

        records = [
            {
                'id': current_contract(session) or 'no_current_contract',
                'revision': max((c['revision'] for c in records), default=0),
                'layer': 'public_contract_directory',
                'entries': [
                    {k: c[k] for k in ('id', 'question', 'reuse_scope')}
                    for c in records
                ],
                'qualification': 'Complete immutable directory at this source frontier. Entries are pointers, not read amendment content; use exact ids for answers.',
            }
        ]
    else:
        records = records[:limit]
    return records


def knowledge_records(
    session,
    retrieval_question,
    *,
    context,
    domain,
    family,
    roles,
    ids,
    limit,
    knowledge_revision,
    revision,
    frontier,
    version_snapshot,
    view,
):
    """Read the selected knowledge and attach provenance only for the detail view."""
    records = library.read_knowledge(
        session.store,
        retrieval_question,
        context=context,
        dependencies=session.dependencies,
        domain=domain,
        family=family,
        roles=roles,
        ids=ids,
        limit=limit,
        at=session.frozen_knowledge_revision
        if knowledge_revision is None
        else knowledge_revision,
        case_at=revision,
        frontier=frontier,
        snapshot=version_snapshot,
    )
    if view == 'detail':
        for record in records:
            record['drill_down']['source_coverage'] = library.source_coverage(
                session.store, record['drill_down']['refs']
            )
            basis = session.store.db.execute(
                'SELECT basis FROM knowledge_contract_basis WHERE revision=?',
                (record['revision'],),
            ).fetchone()
            if basis:
                record['drill_down']['configuration_basis'] = json.loads(basis[0])
    return records


def case_records(
    session,
    retrieval_question,
    *,
    context,
    domain,
    family,
    roles,
    case_refs,
    limit,
    revision,
    frontier,
    version_snapshot,
    mode,
):
    """Keep exact selections in caller order and rank discovery by scope and relevance."""
    result = session.store.read(
        retrieval_question,
        context=context,
        dependencies=session.dependencies,
        episode=session.episode,
        at=revision,
        limit=limit,
        evidence_cutoff=frontier,
        domain=domain,
        family=family,
        roles=roles,
        structured=True,
        include_unresolved=True,
        claim_refs=case_refs,
        browse=mode == 'browse',
        owned_versions=(version_snapshot or {}).get('cases', {}),
    )
    pool = result['selected'] + result['historical_events'] + result['review_required']

    def rank(item):
        q = item['qualification']
        qualification = (
            q['category'] != 'conditional_candidate',
            bool(q['different_conditions']),
            len(q['unknown_conditions']),
            -item['revision'],
        )
        if mode == 'search' and case_refs is None and retrieval_question:
            return (item['retrieval_score_bm25'], *qualification)
        return (
            qualification[0],
            qualification[1],
            item['retrieval_score_bm25'],
            *qualification[2:],
        )

    if case_refs is not None:
        order = {ref['id']: i for i, ref in enumerate(case_refs)}
        selected = sorted(pool, key=lambda item: order[item['id']])
    else:
        selected = sorted(pool, key=rank)[:limit]
    records = [
        conditional_card(item, session.store, session.dependencies) for item in selected
    ]
    return records, selected, result
