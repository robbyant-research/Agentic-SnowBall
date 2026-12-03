"""Search case revisions within their read frontier and qualify the results."""
from __future__ import annotations

import json

from ..instances import dated_instance
from ..qualification import binding_snapshot, qualify
from ..retrieval import content_terms, sufficient_overlap
from ..state import compare_states, evidence_state


def read_cases(
    store,
    query: str,
    *,
    context: dict,
    dependencies: dict[str, str],
    episode: str,
    at: int | None = None,
    limit: int = 6,
    current_observation: dict | None = None,
    evidence_cutoff: dict | None = None,
    domain: str | None = None,
    family: str | None = None,
    roles: dict | None = None,
    structured: bool = False,
    include_unresolved: bool = False,
    claim_refs: list | None = None,
    browse: bool = False,
    owned_versions: dict | None = None,
) -> dict:
    at = store.revision if at is None else at
    owned_versions = owned_versions or {}
    if (
        store.db.execute('SELECT COUNT(*) FROM claims WHERE revision<=?', (at,)).fetchone()[0]
        != store.db.execute(
            'SELECT COUNT(*) FROM claim_reading WHERE revision<=?', (at,)
        ).fetchone()[0]
    ):
        raise ValueError(
            'Unsupported old memory; use an explicitly derived snapshot, not a runtime fallback'
        )
    requested = (
        {ref['id']: ref['revision'] for ref in claim_refs} if claim_refs is not None else None
    )
    if requested is None:
        latest = store.db.execute(
            """SELECT c.*,g.entity,g.observable,g.source_episode,cr.role
                FROM claims c JOIN claim_reading cr ON cr.revision=c.revision
                LEFT JOIN claim_grounding g ON g.revision=c.revision
                WHERE c.revision IN (SELECT MAX(revision) FROM claims WHERE revision<=? GROUP BY id)
                ORDER BY c.revision DESC""",
            (at,),
        ).fetchall()
        latest_by_id = {row['id']: row for row in latest}
        for identifier, revision in owned_versions.items():
            if revision <= at:
                continue
            row = store.db.execute(
                'SELECT c.*,g.entity,g.observable,g.source_episode,cr.role FROM claims c '
                'JOIN claim_reading cr ON cr.revision=c.revision LEFT JOIN claim_grounding g ON g.revision=c.revision '
                'WHERE c.id=? AND c.revision=?',
                (identifier, revision),
            ).fetchone()
            if row is None:
                raise ValueError('Unknown owned case revision')
            latest_by_id[identifier] = row
        latest = list(latest_by_id.values())
    if requested is not None:
        latest = []
        for identifier, revision in requested.items():
            r = store.db.execute(
                'SELECT c.*,g.entity,g.observable,g.source_episode,cr.role FROM claims c '
                'JOIN claim_reading cr ON cr.revision=c.revision LEFT JOIN claim_grounding g ON g.revision=c.revision '
                'WHERE c.id=? AND c.revision=? AND (c.revision<=? OR c.revision=?)',
                (identifier, revision, at, owned_versions.get(identifier, -1)),
            ).fetchone()
            if r is None:
                raise ValueError('Unknown case revision')
            latest.append(r)
    outside = []

    def available(source):
        ref = store.db.execute('SELECT run,sequence FROM evidence WHERE id=?', (source,)).fetchone()
        return ref is not None and (
            evidence_cutoff is None or ref['sequence'] <= evidence_cutoff.get(ref['run'], -1)
        )

    if evidence_cutoff is not None:
        readable = []
        identifiers = {r['id'] for r in latest}
        for identifier in sorted(identifiers):
            for r in store.db.execute(
                'SELECT c.*,g.entity,g.observable,g.source_episode,cr.role FROM claims c '
                'JOIN claim_reading cr ON cr.revision=c.revision LEFT JOIN claim_grounding g ON g.revision=c.revision '
                'WHERE c.id=? AND (c.revision<=? OR c.revision=?) ORDER BY c.revision DESC',
                (identifier, at, owned_versions.get(identifier, -1)),
            ):
                if requested is not None and r['revision'] != requested[identifier]:
                    continue
                if all(
                    available(source) for source in store.provenance_at(r['revision'])['evidence']
                ):
                    readable.append(r)
                    break
                outside.append(f"{r['id']}@{r['revision']}")
        latest = readable
    # Navigation belongs to the selected visible revision. An unavailable
    # newer revision must neither hide an old route nor route its old text.
    from ..information import text_available

    latest = [r for r in latest if text_available(r['text']) and text_available(r['conditions'])]
    if structured:
        clauses = []
        values = []
        for field, value in [('domain', domain), ('family', family)]:
            if value is not None:
                clauses.append(field + '=?')
                values.append(value)
        for key, value in (roles or {}).items():
            clauses.append(
                "(json_extract(roles,?) IS NULL OR json_extract(roles,?) IN ('unknown',?))"
            )
            values.extend(['$.' + key, '$.' + key, value])
        sql = 'SELECT revision FROM case_navigation' + (
            ' WHERE ' + ' AND '.join(clauses) if clauses else ''
        )
        revisions = {r[0] for r in store.db.execute(sql, values)}
        latest = [r for r in latest if r['revision'] in revisions]
    search_key = (
        at,
        tuple(sorted(r['revision'] for r in latest)),
        tuple(sorted(evidence_cutoff.items())) if evidence_cutoff is not None else None,
    )
    if store._search_revision != search_key:
        with store.transaction():
            store.db.execute('DELETE FROM temp.knowledge_search')
            indexed = []
            for r in latest:
                dated = store.db.execute(
                    'SELECT d.patch FROM decisions d JOIN claims c ON c.revision=d.revision '
                    'WHERE d.accepted=1 AND c.id=? AND c.revision<=? ORDER BY c.revision',
                    (r['id'], r['revision']),
                )
                texts = [r['text']]
                for d in dated:
                    patch = json.loads(d[0])
                    if evidence_cutoff is None or all(
                        available(source) for source in patch['evidence']
                    ):
                        if text_available(patch['text']):
                            texts.append(patch['text'])
                texts = list(dict.fromkeys(texts))
                indexed.append(
                    (
                        r['revision'],
                        '\n'.join(texts),
                        ' '.join(
                            str(v)
                            for k, v in json.loads(r['conditions']).items()
                            if k not in {'task', 'phase', 'episode'}
                        ),
                    )
                )
            store.db.executemany(
                'INSERT INTO temp.knowledge_search(rowid,text,conditions) VALUES(?,?,?)', indexed
            )
        store._search_revision = search_key
    if browse and (not structured or (domain is None and family is None)):
        raise ValueError('Structured browse requires an explicit route')
    terms = content_terms(query)[:24]
    matching = {}
    if terms:
        q = ' OR '.join('"' + term.replace('"', '""') + '"' for term in terms)
        matching = {
            row[0]: row[1]
            for row in store.db.execute(
                'SELECT rowid,bm25(knowledge_search),text,conditions FROM temp.knowledge_search '
                'WHERE knowledge_search MATCH ?',
                (q,),
            )
            if sufficient_overlap(terms, row[2] + ' ' + row[3])
        }
    if requested is not None or browse:
        matching = {row['revision']: 0 for row in latest}
    candidates, historical, reviews, index = (
        [],
        [],
        [],
        ({'outside_source_frontier': outside} if outside else {}),
    )
    for row in latest:
        if row['revision'] not in matching:
            index.setdefault('lexically_unmatched', []).append(f"{row['id']}@{row['revision']}")
            continue
        provenance = store.provenance_at(row['revision'])
        pins, conditions = json.loads(row['dependencies']), json.loads(row['conditions'])
        observations = [
            source
            for source in provenance['evidence']
            if store.db.execute('SELECT kind FROM evidence WHERE id=?', (source,)).fetchone()[0]
            == 'observation'
        ]
        bindings = {
            source: binding_snapshot(store.db, source, evidence_cutoff) for source in observations
        }
        source_runs = sorted(
            {
                store.db.execute('SELECT run FROM evidence WHERE id=?', (source,)).fetchone()[0]
                for source in observations
            }
        )
        qualification = qualify(
            role=row['role'],
            conditions=conditions,
            pins=pins,
            context=context,
            dependencies=dependencies,
            source_episode=source_runs[0] if len(source_runs) == 1 else None,
            episode=episode,
            source_bindings=bindings,
        )
        revised_sources = []
        for source in observations:
            if evidence_cutoff is None:
                annotation = store.db.execute(
                    'SELECT pins FROM observation_dependencies WHERE observation_id=?', (source,)
                ).fetchone()
                observed = json.loads(annotation[0]) if annotation else {}
            else:
                # Mutable latest annotations are not an as-of ledger. Only
                # source-bounded declarations may revise an old binding.
                observed = store.evidence_payload(source).get('dependencies', {}).copy()
                for arm, binding in bindings[source].items():
                    observed[f'attachment:{arm}'] = binding.get('binding_id')
            if any(
                observed.get(k) is not None and observed[k] != v
                for k, v in pins.items()
                if k == 'body' or k.startswith(('attachment:', 'part:'))
            ):
                revised_sources.append(source)
        qualification['source_interpretation_revised'] = revised_sources
        if revised_sources:
            qualification['category'] = 'source_interpretation_revised'
            qualification['metric_qualification'] = 'incomparable_revised_source_interpretation'
        review = store.db.execute(
            'SELECT * FROM claim_reviews WHERE revision=?', (row['revision'],)
        ).fetchone()
        relation = store.db.execute(
            'SELECT * FROM interaction_evidence WHERE revision=?', (row['revision'],)
        ).fetchone()
        item = dict(
            id=row['id'],
            revision=row['revision'],
            kind=row['kind'],
            module=row['module'],
            reading_role=row['role'],
            text=row['text'],
            conditions=conditions,
            epistemic=row['epistemic'],
            status=row['status'],
            dependencies=pins,
            qualification=qualification,
            unknown_conditions=qualification['unknown_conditions'],
            different_conditions=qualification['different_conditions'],
            evidence=provenance['evidence'],
            retrieval_score_bm25=matching.get(row['revision']),
            grounding={
                'entity': row['entity'],
                'observable': row['observable'],
                'publication_episode': row['source_episode'],
                'source_episodes': source_runs,
            },
            application='historical_conditional_evidence_not_current_state_or_metric_guarantee',
        )
        if review:
            item.update(review={**dict(review), 'details': json.loads(review['details'])})
            reviews.append(item)
            continue
        if relation and 'attachment_event_id' in json.loads(relation['capsule']):
            item.update(
                interaction=store._capsule_view(json.loads(relation['capsule'])),
                application='historical_transition_not_current_state_or_general_law',
                changed_dependencies=[k for k, v in pins.items() if dependencies.get(k) != v],
            )
            historical.append(item)
            continue
        if qualification['category'] == 'identity_unresolved' and not include_unresolved:
            index.setdefault('identity_unresolved', []).append(f"{row['id']}@{row['revision']}")
            continue
        item['execution_protocol_comparison'] = (
            'unknown_historical_execution_recheck_dynamics'
            if 'execution' not in pins
            else 'same'
            if pins['execution'] == dependencies.get('execution')
            else 'different'
        )
        item['text_role'] = 'candidate_proposition_not_latest_support_observation'
        item['latest_dated_instance'] = dated_instance(store.db, row['revision'])
        item['historical_counterexample_index'] = {
            'total_records': len(provenance['counterexamples']),
            'latest': provenance['counterexamples'][-1:],
            'access': 'management read_evidence retains original negative conditions',
        }
        item['counterexample_evidence'] = (
            provenance['counterexamples'][-1]['evidence'] if provenance['counterexamples'] else []
        )
        candidates.append(item)
    # A contradiction stays attached to its candidate; collect before the ordinary cap.
    def rank(item):
        q = item['qualification']
        values = q['physical_conditions'].values()
        qualification = (
            q['category'] != 'conditional_candidate',
            -sum(v == 'match_declared' for v in values),
            len(q['unknown_conditions']),
            -item['revision'],
        )
        if terms and requested is None and not browse:
            return (item['retrieval_score_bm25'], *qualification)
        return (
            qualification[0],
            qualification[1],
            item['retrieval_score_bm25'],
            *qualification[2:],
        )

    candidates.sort(key=rank)
    negatives = [c for c in candidates if c['historical_counterexample_index']['total_records']]
    ordinary = [c for c in candidates if c not in negatives]
    pool = sorted(ordinary + historical + reviews, key=rank)
    chosen = {c['revision'] for c in pool[:limit]}
    selected = negatives + [c for c in ordinary if c['revision'] in chosen]
    for c in pool[limit:]:
        index.setdefault('budget', []).append(f"{c['id']}@{c['revision']}")
    historical = sorted([c for c in historical if c['revision'] in chosen], key=rank)
    reviews = sorted([c for c in reviews if c['revision'] in chosen], key=rank)
    source_observations = {}
    for item in selected + historical[:limit] + reviews[:limit]:
        sources = set(item['evidence'])
        if item.get('latest_dated_instance'):
            sources.update(item['latest_dated_instance']['evidence'])
        for source in sources:
            if (
                source in source_observations
                or store.db.execute('SELECT kind FROM evidence WHERE id=?', (source,)).fetchone()[0]
                != 'observation'
            ):
                continue
            data = store.evidence_payload(source)
            source_observations[source] = {
                'state': evidence_state(data),
                'dependencies': data.get('dependencies', {}),
            }
            if current_observation is not None:
                source_observations[source]['source_state_comparison'] = compare_states(
                    data, current_observation
                )
    return dict(
        knowledge_revision=at,
        query=query,
        selected=selected,
        historical_events=historical[:limit],
        review_required=reviews[:limit],
        source_observations=source_observations,
        omission_index={k: {'count': len(v), 'ids': v} for k, v in index.items()},
        retrieval_mode=(
            'no_cases_for_navigation'
            if not latest
            else (
                'question_relevance_then_qualification'
                if terms and requested is None and not browse
                else 'physical_qualification_then_lexical'
            )
            if matching
            else 'no_lexical_match'
        ),
        relevant_counterexamples=len(negatives),
        caution='Model declarations remain provisional; unknown differs from known different. Task labels are not physical identity.',
    )
