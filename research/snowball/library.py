"""Versioned knowledge views, retrieval, and the entry points used by the runtime."""

from __future__ import annotations

import json

from .qualification import compare_conditions, unknown as unknown_value
from .retrieval import content_terms
from .storage import catalog, knowledge_publication, visibility

FAMILIES = catalog.FAMILIES
initialize = catalog.initialize
classify_archived_case = catalog.classify_archived_case
organize_archive = catalog.organize_archive
route = catalog.route
navigation = catalog.navigation
source_visible = visibility.source_visible
_VisibilityRead = visibility._VisibilityRead
_visibility_snapshot = visibility._visibility_snapshot
case_visible = visibility.case_visible
latest_case = visibility.latest_case
knowledge_visible = visibility.knowledge_visible
latest_knowledge = visibility.latest_knowledge
lineage_roots = visibility.lineage_roots
publish_knowledge = knowledge_publication.publish_knowledge
case_reference_issues = knowledge_publication.case_reference_issues


def navigation_warnings(store, refs, dependencies, case_at, knowledge_at, frontier, snapshot):
    """One-hop qualifications of exact navigation targets; never support or eligibility.

    Flags describe the cited version, plus revision/retirement of its latest
    visible version. A knowledge target's direct supporting/counter cases are
    checked, but its own navigation links are not recursively qualified.
    """
    warnings = []
    for ref in refs:
        typ = ref['type']
        if typ != 'knowledge' and not (typ == 'case' and ref['relation'] == 'related'):
            continue
        table = 'reusable_knowledge' if typ == 'knowledge' else 'claims'
        source = store.db.execute(
            'SELECT * FROM ' + table + ' WHERE id=? AND revision=?', (ref['id'], ref['revision'])
        ).fetchone()
        current = (
            latest_knowledge(store, ref['id'], case_at, knowledge_at, frontier, snapshot)
            if typ == 'knowledge'
            else latest_case(store, ref['id'], case_at, frontier, snapshot)
        )
        if source is None or current is None:
            raise ValueError('Navigation source is not visible at the read frontier')
        flags = set()
        if current['revision'] != ref['revision']:
            flags.add('revised')
        if typ == 'case':
            if (
                source['status'] == 'contested'
                or store.db.execute(
                    'SELECT 1 FROM claim_reviews WHERE revision=?', (source['revision'],)
                ).fetchone()
            ):
                flags.add('contested')
        else:
            if source['status'] != 'active' or current['status'] != 'active':
                flags.add('retired')
            for case_ref in json.loads(source['refs']):
                if case_ref['type'] != 'case' or case_ref['relation'] == 'related':
                    continue
                case = store.db.execute(
                    'SELECT * FROM claims WHERE id=? AND revision=?',
                    (case_ref['id'], case_ref['revision']),
                ).fetchone()
                latest = latest_case(store, case_ref['id'], case_at, frontier, snapshot)
                if latest is None or latest['revision'] != case_ref['revision']:
                    flags.add('revised')
                if (
                    case_ref['relation'] == 'counter'
                    or case is None
                    or case['status'] == 'contested'
                    or store.db.execute(
                        'SELECT 1 FROM claim_reviews WHERE revision=?', (case_ref['revision'],)
                    ).fetchone()
                ):
                    flags.add('contested')
            for key, value in json.loads(source['dependencies']).items():
                if unknown_value(value) or unknown_value(dependencies.get(key)):
                    flags.add('dependency_unknown')
                elif dependencies[key] != value:
                    flags.add('dependency_changed')
        if flags:
            warnings.append(
                {
                    'type': typ,
                    'id': ref['id'],
                    'cited': ref['revision'],
                    'current': current['revision'],
                    'flags': sorted(flags),
                }
            )
    return warnings


def knowledge_view(
    store,
    row,
    context,
    dependencies,
    *,
    case_at=None,
    knowledge_at=None,
    frontier=None,
    snapshot=None,
):
    case_at = store.revision if case_at is None else case_at
    knowledge_at = (
        store.db.execute('SELECT COALESCE(MAX(revision),0) FROM reusable_knowledge').fetchone()[0]
        if knowledge_at is None
        else knowledge_at
    )
    conditions = json.loads(row['conditions'])
    pins = json.loads(row['dependencies'])
    refs = json.loads(row['refs'])
    changed = [
        k
        for k, v in pins.items()
        if not unknown_value(v) and not unknown_value(dependencies.get(k)) and dependencies[k] != v
    ]
    unverified_pins = [
        k for k, v in pins.items() if unknown_value(v) or unknown_value(dependencies.get(k))
    ]
    comparison = compare_conditions(conditions, context)
    unknown = [k for k, v in comparison.items() if v == 'unknown']
    descriptions = {
        k: {'source': v, 'current': context[k]}
        for k, v in conditions.items()
        if k in context and v != context[k]
    }
    different = []
    runs = set()
    support = set()
    counters = set()
    related = set()
    stale = []
    contested = False
    for ref in refs:
        if ref['type'] == 'case':
            case = store.db.execute(
                'SELECT * FROM claims WHERE id=? AND revision=?', (ref['id'], ref['revision'])
            ).fetchone()
            latest = latest_case(store, ref['id'], case_at, frontier, snapshot)
            role = ref['relation']
            if role != 'related' and (latest is None or latest['revision'] != ref['revision']):
                stale.append(ref['id'])
            if role == 'counter':
                counters.add(ref['id'])
                contested = True
            elif role == 'related':
                related.add(ref['id'])
            else:
                support.add(ref['id'])
                contested |= (
                    case is None
                    or case['status'] == 'contested'
                    or bool(
                        store.db.execute(
                            'SELECT 1 FROM claim_reviews WHERE revision=?', (ref['revision'],)
                        ).fetchone()
                    )
                )
                for source in store.provenance_at(ref['revision'])['evidence']:
                    runs.add(
                        store.db.execute(
                            'SELECT run FROM evidence WHERE id=?', (source,)
                        ).fetchone()[0]
                    )
    warnings = navigation_warnings(
        store, refs, dependencies, case_at, knowledge_at, frontier, snapshot
    )
    roots = lineage_roots(store, runs)
    supported = bool(support) or row['strength'] == 'configuration'
    counter_sources = []
    claim_fields = (
        'domain',
        'family',
        'question',
        'text',
        'conditions',
        'params',
        'dependencies',
        'strength',
        'use_hint',
        'unknowns',
    )
    base = row
    history_known = True
    if any(ref.get('type') == 'case' and ref.get('relation') == 'counter' for ref in refs):
        for previous in store.db.execute(
            'SELECT * FROM reusable_knowledge WHERE id=? AND revision<? ORDER BY revision DESC',
            (row['id'], row['revision']),
        ):
            if (
                previous['revision'] > knowledge_at
                and (snapshot or {}).get('knowledge', {}).get(row['id']) != previous['revision']
            ) or not knowledge_visible(
                store, previous, case_at, knowledge_at, frontier, snapshot=snapshot
            ):
                history_known = False
                break
            if any(previous[k] != row[k] for k in claim_fields):
                break
            base = previous
    original_counters = {
        (r.get('type'), r.get('id'), r.get('revision'), r.get('reason'))
        for r in json.loads(base['refs'])
        if r.get('relation') == 'counter'
    }
    for ref in refs:
        if ref.get('type') == 'case' and ref.get('relation') == 'counter':
            counter_sources.append(
                {
                    'type': ref['type'],
                    'id': ref['id'],
                    'revision': ref['revision'],
                    'author_reason': ref.get('reason', ''),
                    'added_with_unchanged_statement': (
                        (ref.get('type'), ref.get('id'), ref.get('revision'), ref.get('reason'))
                        not in original_counters
                    )
                    if history_known
                    else None,
                }
            )
    return {
        'id': row['id'],
        'revision': row['revision'],
        'domain': row['domain'],
        'family': row['family'],
        'question': row['question'],
        'text': row['text'],
        'conditions': conditions,
        'params': json.loads(row['params']),
        'depends_on': sorted(pins),
        'strength': row['strength'],
        'use': row['use_hint'],
        'unknowns': json.loads(row['unknowns']),
        'status': row['status'],
        'applicability': {
            'changed_dependencies': changed,
            'unknown_conditions': unknown,
            'different_conditions': different,
            'different_descriptions': descriptions,
            'unknown_dependencies': unverified_pins,
        },
        'support_cases': len(support),
        'support_episodes': len(runs),
        'source_lineages': len(roots),
        'counter_cases': len(counters),
        **({'counter_sources': counter_sources} if counter_sources else {}),
        'related_cases': len(related),
        'source_revised': sorted(set(stale)),
        'source_contested': bool(contested),
        **({'related_warnings': warnings} if warnings else {}),
        'default_eligible': supported
        and row['status'] == 'active'
        and row['strength'] != 'hypothesis'
        and not (changed or unverified_pins or different or contested or stale),
        'drill_down': {
            'refs': refs,
            'qualification': 'Secondary evidence; IF premises are not established current state or verified physics',
        },
    }


def knowledge_facets(store, row):
    """Labels stay attached to each support case; union values never create a new relation."""
    return [
        json.loads(nav[0]) if nav else {}
        for ref in json.loads(row['refs'])
        if ref['type'] == 'case' and ref['relation'] == 'support'
        for nav in [
            store.db.execute(
                'SELECT roles FROM case_navigation WHERE revision=?', (ref['revision'],)
            ).fetchone()
        ]
    ]


def source_coverage(store, refs):
    """Source chronology, not a route, stage order, or an inference of failed gaps."""
    runs = {}
    for ref in refs:
        if ref['type'] != 'case':
            continue
        for source in store.provenance_at(ref['revision'])['evidence']:
            row = store.db.execute(
                "SELECT run,sequence FROM evidence WHERE id=? AND kind='receipt'", (source,)
            ).fetchone()
            if row:
                runs.setdefault(row['run'], {})[source] = row['sequence']
    result = []
    for run, covered in sorted(runs.items()):
        receipts = store.db.execute(
            "SELECT id,sequence FROM evidence WHERE run=? AND kind='receipt' AND sequence BETWEEN ? AND ? ORDER BY sequence",
            (run, min(covered.values()), max(covered.values())),
        ).fetchall()
        result.append(
            {
                'run': run,
                'covered_receipts': [r['id'] for r in receipts if r['id'] in covered],
                'uncovered_between_sources': [r['id'] for r in receipts if r['id'] not in covered],
            }
        )
    return {
        'traces': result,
        'qualification': 'Coverage navigation only. List/ref order is not phase order. Gaps are not automatically failures; separate traces are not one continuous demonstrated procedure.',
    }


def visible_knowledge(
    store,
    *,
    domain=None,
    family=None,
    roles=None,
    ids=None,
    at=None,
    case_at=None,
    frontier=None,
    snapshot=None,
):
    from .information import text_available

    initialize(store)
    route(domain, family)
    with _visibility_snapshot(store):
        case_at = store.revision if case_at is None else case_at
        at = (
            store.db.execute('SELECT COALESCE(MAX(revision),0) FROM reusable_knowledge').fetchone()[
                0
            ]
            if at is None
            else at
        )
        # Pick the latest *visible* version, rather than hiding an id whose newer version is beyond the source cutoff.
        identifiers = (
            ids
            if ids is not None
            else [
                r[0]
                for r in store.db.execute(
                    'SELECT DISTINCT id FROM reusable_knowledge WHERE revision<=?', (at,)
                )
            ]
        )
        if ids is None:
            identifiers = list(
                dict.fromkeys([*identifiers, *(snapshot or {}).get('knowledge', {})])
            )
        rows = []
        visibility_memo = {}
        read = (
            _VisibilityRead(store, case_at, frontier, snapshot, at)
            if len(identifiers) >= 128
            else None
        )
        for identifier in identifiers:
            row = latest_knowledge(
                store,
                identifier,
                case_at,
                at,
                frontier,
                snapshot,
                _memo=visibility_memo,
                _read=read,
            )
            if row is not None and not all(
                text_available(row[key])
                for key in ('question', 'text', 'use_hint', 'conditions', 'unknowns', 'params')
            ):
                continue
            if ids is None and row is not None and row['status'] != 'active':
                continue
            if (
                row is not None
                and (domain is None or row['domain'] == domain)
                and (family is None or row['family'] == family)
            ):
                if roles:
                    facets = knowledge_facets(store, row)
                    if facets and not any(
                        all(f.get(k) in (None, 'unknown', v) for k, v in roles.items())
                        for f in facets
                    ):
                        continue
                rows.append(row)
        return rows


def knowledge_source_counts(store, rows, source_ids):
    """Count exact K ref roles that intersect visible sources, not independent trials."""
    provenance = {}
    matched = {}
    for row in rows:
        counts = {'support': 0, 'counter': 0, 'related': 0, 'direct_evidence': 0}
        seen = set()
        for ref in json.loads(row['refs']):
            kind = ref['type']
            if kind == 'knowledge':
                continue
            identity = (kind, ref['id'], ref.get('revision'), ref.get('relation'))
            if identity in seen:
                continue
            seen.add(identity)
            if kind == 'case':
                revision = ref['revision']
                if revision not in provenance:
                    provenance[revision] = set(store.provenance_at(revision)['evidence'])
                present = bool(provenance[revision] & source_ids)
                relation = ref['relation']
            else:
                present = ref['id'] in source_ids
                relation = 'direct_evidence'
            if present:
                counts[relation] += 1
        if any(counts.values()):
            matched[(row['id'], row['revision'])] = counts
    return matched


def lexical_knowledge(
    store, rows, question, *, context, dependencies, roles=None, ids=None, limit=20
):
    terms = content_terms(question or '')
    results = []
    # SQLite FTS5, rebuilt only over this request's visible versions. No future-version rank leakage.
    scores = {}
    if ids is None and terms:
        versions = {row['revision'] for row in rows}
        store.db.execute(
            'CREATE VIRTUAL TABLE IF NOT EXISTS temp.reusable_search USING fts5(question,text,use_hint,conditions,params)'
        )
        indexed = {r[0] for r in store.db.execute('SELECT rowid FROM temp.reusable_search')}
        # Actual SQLite contents make rollback safe; exact reads never disturb this corpus.
        store.db.executemany(
            'DELETE FROM temp.reusable_search WHERE rowid=?',
            ((v,) for v in sorted(indexed - versions)),
        )
        for row in rows:
            if row['revision'] in indexed:
                continue
            parameters = [
                {k: p[k] for k in ('name', 'value', 'unit', 'frame')}
                for p in json.loads(row['params'])
            ]
            store.db.execute(
                'INSERT INTO temp.reusable_search(rowid,question,text,use_hint,conditions,params) VALUES(?,?,?,?,?,?)',
                (
                    row['revision'],
                    row['question'],
                    row['text'],
                    row['use_hint'],
                    row['conditions'],
                    json.dumps(parameters),
                ),
            )
        query = ' OR '.join('"' + term.replace('"', '""') + '"' for term in terms)
        scores = {
            row[0]: row[1]
            for row in store.db.execute(
                'SELECT rowid,bm25(reusable_search) FROM temp.reusable_search WHERE reusable_search MATCH ?',
                (query,),
            )
        }
    for row in rows:
        if ids is None and terms and row['revision'] not in scores:
            continue
        score = scores.get(row['revision'], 0.0)
        pins = json.loads(row['dependencies'])
        changed = sum(
            not unknown_value(v) and not unknown_value(dependencies.get(k)) and dependencies[k] != v
            for k, v in pins.items()
        )
        unknown = sum(
            v == 'unknown'
            for v in compare_conditions(json.loads(row['conditions']), context).values()
        )
        role_unknown = bool(roles) and not any(
            all(f.get(k) == v for k, v in roles.items()) for f in knowledge_facets(store, row)
        )
        # A question first selects its subject. Unchanged pins cannot make an
        # unrelated subject relevant; all applicability warnings remain intact.
        rank = (
            (score, changed, role_unknown, unknown, -row['revision'])
            if terms and ids is None
            else (changed, role_unknown, score, unknown, -row['revision'])
        )
        results.append((rank, row))
    if ids is not None:
        order = {identifier: i for i, identifier in enumerate(ids)}
        results.sort(key=lambda item: order[item[1]['id']])
    else:
        results.sort(key=lambda item: item[0])
    return [row for _, row in results[:limit]]


def read_knowledge(
    store,
    question,
    *,
    context,
    dependencies,
    domain=None,
    family=None,
    roles=None,
    ids=None,
    limit=4,
    at=None,
    case_at=None,
    frontier=None,
    snapshot=None,
):
    initialize(store)
    case_at = store.revision if case_at is None else case_at
    at = (
        store.db.execute('SELECT COALESCE(MAX(revision),0) FROM reusable_knowledge').fetchone()[0]
        if at is None
        else at
    )
    rows = visible_knowledge(
        store,
        domain=domain,
        family=family,
        roles=roles,
        ids=ids,
        at=at,
        case_at=case_at,
        frontier=frontier,
        snapshot=snapshot,
    )
    ordered = lexical_knowledge(
        store,
        rows,
        question,
        context=context,
        dependencies=dependencies,
        roles=roles,
        ids=ids,
        limit=limit,
    )
    return [
        knowledge_view(
            store,
            row,
            context,
            dependencies,
            case_at=case_at,
            knowledge_at=at,
            frontier=frontier,
            snapshot=snapshot,
        )
        for row in ordered
    ]
