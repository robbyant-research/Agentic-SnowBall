"""Validate and append knowledge revisions and their exact supporting references."""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from ..qualification import unknown as unknown_value
from .catalog import initialize, route
from .encoding import encoded
from .visibility import knowledge_visible, source_visible


def case_reference_issues(refs):
    """All missing case relation fields, with the caller's original ID/local handle."""
    issues = []
    for index, ref in enumerate(refs):
        if ref.get('type') != 'case':
            continue
        missing = []
        if ref.get('relation') not in ('support', 'counter', 'related'):
            missing.append('relation')
        if not isinstance(ref.get('reason'), str) or not ref['reason'].strip():
            missing.append('reason')
        if missing:
            issues.append(
                {
                    'path': f'refs[{index}]',
                    'source': {k: ref[k] for k in ('id', 'local', 'revision') if k in ref},
                    'missing_or_invalid': missing,
                }
            )
    return issues


def publish_knowledge(
    store,
    op,
    *,
    allowed,
    visible_cases,
    visible_knowledge,
    dependencies,
    frontier,
    related_statement_versions=None,
    related_scope=None,
    projection_validator=None,
):
    """Input refs are host-resolved exact versions. No current pins are substituted for historical sources."""
    from ..information import text_available

    if not text_available(
        json.dumps(
            {
                key: op[key]
                for key in ('question', 'text', 'use', 'conditions', 'unknowns', 'params')
                if key in op
            },
            ensure_ascii=False,
        )
    ):
        raise ValueError(
            'knowledge_requires_observable_physical_information_not_simulator_counters_or_outcomes'
        )
    initialize(store)
    action = op.get('op')
    identifier = op.get('id')
    previous = None
    if action not in ('add', 'revise', 'retire', 'append_refs'):
        raise ValueError('Unknown knowledge operation')
    if action == 'add' and identifier is not None:
        raise ValueError('Knowledge IDs are host allocated')
    if action != 'add':
        previous = store.db.execute(
            'SELECT * FROM reusable_knowledge WHERE id=? ORDER BY revision DESC LIMIT 1',
            (identifier,),
        ).fetchone()
        if previous is None:
            raise ValueError(
                'Unknown knowledge ID for update: '
                + json.dumps(
                    {
                        'knowledge_id': identifier,
                        'repair': 'Find the existing knowledge ID; add allocates a new ID. Do not invent a revision or replacement source.',
                    }
                )
            )
        if visible_knowledge.get(identifier) != previous['revision']:
            append = action == 'append_refs'
            raise ValueError(
                (
                    'Reference append requires a current actually read complete statement or detail: '
                    if append
                    else 'Knowledge update requires current actually read full detail: '
                )
                + json.dumps(
                    {
                        'knowledge_id': identifier,
                        'current_revision': previous['revision'],
                        'actually_read_revision': visible_knowledge.get(identifier),
                        'read': {
                            'level': 'knowledge',
                            'view': 'statement' if append else 'detail',
                            'ids': [identifier],
                        },
                        'repair': (
                            'Read the complete current target statement or detail; new references retain their own source read requirements. '
                            if append
                            else 'Read the complete current detail, including every continuation page; a statement does not permit revise/retire. '
                        )
                        + 'If this snapshot cannot expose the current revision, leave the update unresolved; do not substitute version numbers. Read completeness and source contract compatibility are independent checks.',
                    }
                )
            )
    if action == 'append_refs':
        if previous['status'] != 'active':
            raise ValueError(
                'append_refs requires active knowledge; use revise for an explicit status change'
            )
        if set(op) - {'op', 'id', 'refs'}:
            raise ValueError(
                'append_refs accepts only id and new refs; use revise to change meaning'
            )
        old_refs = json.loads(previous['refs'])
        new_refs = []
        for ref in op.get('refs', []):
            old = next(
                (r for r in old_refs if (r['type'], r['id']) == (ref.get('type'), ref.get('id'))),
                None,
            )
            if old is not None:
                if ref != old:
                    raise ValueError(
                        'append_refs cannot change a source revision, relation or reason; use revise'
                    )
            elif ref not in new_refs:
                new_refs.append(ref)
        if not new_refs:
            return {
                'id': identifier,
                'revision': previous['revision'],
                'status': previous['status'],
                'unchanged': True,
            }
        op = {
            'op': 'revise',
            'id': identifier,
            **{k: previous[k] for k in ('domain', 'family', 'question', 'text', 'strength')},
            'conditions': json.loads(previous['conditions']),
            'params': json.loads(previous['params']),
            'depends_on': list(json.loads(previous['dependencies'])),
            'use': previous['use_hint'],
            'unknowns': json.loads(previous['unknowns']),
            'refs': old_refs + new_refs,
        }
    contract_basis = {}
    if action == 'retire':
        if not op.get('reason'):
            raise ValueError('Retirement needs a reason')
        data = dict(previous)
        data['status'] = 'retired'
    else:
        domain, family = op.get('domain'), op.get('family')
        route(domain, family)
        if domain is None or family is None:
            raise ValueError('Knowledge needs a domain/family')
        for key, maximum in [('question', 600), ('text', 1800), ('use', 900)]:
            value = op.get(key)
            if not isinstance(value, str) or not value:
                raise ValueError(
                    key + ': nonempty string required; maximum' + str(maximum) + ' UTF-8 bytes'
                )
            if len(value.encode()) > maximum:
                raise ValueError(
                    key
                    + ': '
                    + str(len(value.encode()))
                    + ' UTF-8 bytes; maximum'
                    + str(maximum)
                    + ' bytes'
                )
        conditions = op.get('conditions', {})
        unknowns = op.get('unknowns', [])
        if (
            not isinstance(conditions, dict)
            or len(conditions) > 5
            or any(not isinstance(v, str) or not v for v in conditions.values())
        ):
            raise ValueError('At most five material IF conditions required')
        if not isinstance(unknowns, list) or any(not isinstance(v, str) for v in unknowns):
            raise ValueError('Explicit unknowns required')
        refs = op.get('refs', [])
        strength = op.get('strength')
        if strength not in ('configuration', 'observation', 'hypothesis'):
            raise ValueError('Unknown evidence strength')
        if not refs:
            raise ValueError('Knowledge must have exact sources')
        if len({(r.get('type'), r.get('id')) for r in refs}) != len(refs):
            raise ValueError('Each source appears once per knowledge item')
        reference_issues = case_reference_issues(refs)
        if reference_issues:
            raise ValueError(
                'Case references require relation and specific reason: '
                + json.dumps(reference_issues)
            )
        previous_refs = json.loads(previous['refs']) if previous else []
        contract_keys = set(op.get('depends_on', [])) | ({'body'} if domain == 'body' else set())
        same_statement = bool(previous) and all(
            (
                previous['domain'] == domain,
                previous['family'] == family,
                previous['question'] == op['question'],
                previous['text'] == op['text'],
                json.loads(previous['conditions']) == conditions,
                previous['use_hint'] == op['use'],
                previous['strength'] == strength,
                json.loads(previous['unknowns']) == unknowns,
                json.loads(previous['params']) == op.get('params', []),
                set(json.loads(previous['dependencies'])) == contract_keys,
            )
        )
        pin_sources = []
        support_cases = []
        has_support = False
        configuration_only = True
        for ref_index, ref in enumerate(refs):
            if ref.get('type') == 'case':
                configuration_only &= ref.get('relation') == 'related'
                if visible_cases.get(ref.get('id')) != ref.get('revision') and not (
                    same_statement and ref in previous_refs
                ):
                    raise ValueError(
                        'Changed knowledge interpretation requires actual case reads; inherited refs only preserve an unchanged statement'
                    )
                if ref.get('relation') not in ('support', 'counter', 'related') or not ref.get(
                    'reason'
                ):
                    raise ValueError('Case relation and specific reason required')
                unknown = ref.get('unverified_conditions', [])
                if not isinstance(unknown, list) or not set(unknown) <= conditions.keys():
                    raise ValueError(
                        'refs['
                        + str(ref_index)
                        + '].unverified_conditions: allowed condition keys='
                        + json.dumps(sorted(conditions))
                        + '; got='
                        + json.dumps(unknown)
                    )
                if ref['relation'] == 'support':
                    if unknown:
                        raise ValueError('Unverified material premises may be related, not support')
                    case = store.db.execute(
                        'SELECT * FROM claims WHERE id=? AND revision=?',
                        (ref['id'], ref['revision']),
                    ).fetchone()
                    if case is None:
                        raise ValueError('Unknown case version')
                    if case['epistemic'] == 'hypothesis' and strength != 'hypothesis':
                        raise ValueError('A hypothesis cannot become observed support')
                    has_support = True
                    support_cases.append(case)
                    pin_sources.append(json.loads(case['dependencies']))
            elif ref.get('type') == 'knowledge':
                if (
                    ref.get('relation') != 'related'
                    or not isinstance(ref.get('reason'), str)
                    or not ref['reason'].strip()
                ):
                    raise ValueError(
                        'Knowledge references require relation=related and a specific reason; navigation is not support'
                    )
                if ref.get('id') == identifier:
                    raise ValueError('Knowledge cannot cite itself')
                full = visible_knowledge.get(ref.get('id')) == ref.get('revision')
                statement = (related_statement_versions or {}).get(ref.get('id')) == ref.get(
                    'revision'
                )
                if not (full or statement) and ref not in previous_refs:
                    raise ValueError(
                        'Related knowledge requires a complete actually delivered statement or detail'
                    )
                source = store.db.execute(
                    'SELECT * FROM reusable_knowledge WHERE id=? AND revision=?',
                    (ref['id'], ref['revision']),
                ).fetchone()
                if source is None:
                    raise ValueError('Unknown knowledge version')
                if statement and not full and related_scope is None:
                    raise ValueError(
                        'Statement navigation requires explicit request watermarks and perception profile'
                    )
                if related_scope is not None:
                    own = (related_scope.get('snapshot') or {}).get('knowledge', {})
                    if (
                        source['revision'] > related_scope['knowledge_at']
                        and own.get(source['id']) != source['revision']
                    ) or not knowledge_visible(
                        store,
                        source,
                        related_scope['case_at'],
                        related_scope['knowledge_at'],
                        frontier,
                        snapshot=related_scope.get('snapshot'),
                    ):
                        raise ValueError(
                            'Related knowledge is outside the request source frontier or authorized versions'
                        )
                    from ..perception import select

                    select(related_scope['profile']).check_memory(store)
            elif ref.get('type') == 'evidence':
                if ref.get('id') not in allowed:
                    raise ValueError('Raw source must have been supplied this transaction')
                row = store.db.execute(
                    'SELECT kind FROM evidence WHERE id=?', (ref['id'],)
                ).fetchone()
                if row is None or not source_visible(store, ref['id'], frontier):
                    raise ValueError('Raw source beyond frontier')
                from ..contracts import INTERPRETATION_KINDS

                if row['kind'] in INTERPRETATION_KINDS:
                    raise ValueError(
                        'Episode interpretations/results are candidates, not physical knowledge support'
                    )
                configuration_only &= row['kind'] == 'known_config'
                pin_sources.append(store.evidence_payload(ref['id']).get('dependencies', {}))
            else:
                raise ValueError('Unknown source type')
        if strength == 'configuration' and (not configuration_only or not pin_sources):
            raise ValueError(
                'Only actual known configuration sources establish configuration facts'
            )
        if strength != 'configuration' and not has_support:
            raise ValueError('Nonconfiguration knowledge requires at least one supported case')
        # A counterexample cannot silently vanish when wording is revised. Scope changes must explain reclassification.
        for old in previous_refs:
            if old.get('relation') != 'counter':
                continue
            replacement = next(
                (r for r in refs if r['type'] == 'case' and r['id'] == old['id']), None
            )
            if replacement is None or (
                replacement.get('relation') != 'counter' and not replacement.get('resolution')
            ):
                raise ValueError('Retain counter source or explicitly resolve its scope')
        keys = op.get('depends_on', [])
        if not isinstance(keys, list) or any(not isinstance(k, str) for k in keys):
            raise ValueError('Dependency keys required')
        if domain == 'body' and 'body' not in keys:
            keys = [*keys, 'body']
        pins = {}
        if strength != 'configuration':
            from ..contracts import resolve_case_contracts

            pins, contract_basis = resolve_case_contracts(store, support_cases, keys)
            # Direct evidence may not override the supporting-case contract.
            # Related knowledge is navigation and supplies neither pins nor parameters.
            conflicts = []
            for ref in refs:
                if ref['type'] != 'evidence':
                    continue
                declared = json.loads(
                    store.db.execute(
                        'SELECT payload FROM evidence WHERE id=?', (ref['id'],)
                    ).fetchone()[0]
                ).get('dependencies', {})
                mismatch = {
                    k: {
                        'expected': v,
                        'actual': declared.get(k),
                        'missing_or_unknown': unknown_value(declared.get(k)),
                    }
                    for k, v in pins.items()
                    if unknown_value(declared.get(k)) or declared[k] != v
                }
                if mismatch:
                    conflicts.append(
                        {
                            'type': ref['type'],
                            'id': ref['id'],
                            'revision': ref.get('revision'),
                            'mismatches': mismatch,
                        }
                    )
            if conflicts:
                raise ValueError(
                    'Secondary source contracts differ or are missing: '
                    + json.dumps(
                        {
                            'basis': 'supporting_case_derived_contract_not_current_request',
                            'sources': conflicts,
                            'repair': 'Read permission does not establish compatibility. Direct evidence sources must match the derived contract; navigation provides no support. Do not invent pins or weaken conditions.',
                        },
                        ensure_ascii=False,
                    )
                )
        else:
            for key in keys:
                values = [s.get(key) for s in pin_sources]
                if not values or any(unknown_value(v) or v != values[0] for v in values):
                    raise ValueError(key + ': source contracts differ or are missing')
                pins[key] = values[0]
        parameters = op.get('params', [])
        import math

        if not isinstance(parameters, list):
            raise ValueError('Parameters must be an array')
        for param in parameters:
            if (
                not isinstance(param, dict)
                or not {'name', 'value', 'unit', 'frame', 'source'} <= param.keys()
            ):
                raise ValueError('Every parameter needs name/value/unit/frame/source')
            values = param['value'] if isinstance(param['value'], list) else [param['value']]
            if not values or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in values
            ):
                raise ValueError('Parameter numbers must be finite')
            if any(
                not isinstance(param[k], str) or not param[k] for k in ('name', 'unit', 'frame')
            ):
                raise ValueError('Parameter frame and units required')
            if param['source'] not in refs:
                raise ValueError('Parameter source must be an exact provided reference')
            if (
                param['source']['type'] == 'knowledge'
                or param['source'].get('relation') == 'related'
            ):
                raise ValueError(
                    'Navigation references cannot source parameters; read and cite supporting evidence or a supported case'
                )
        data = {
            'id': identifier or 'n' + uuid.uuid4().hex[:15],
            'domain': domain,
            'family': family,
            'question': op['question'],
            'text': op['text'],
            'conditions': encoded(conditions),
            'params': encoded(parameters),
            'dependencies': encoded(pins),
            'strength': strength,
            'use_hint': op['use'],
            'unknowns': encoded(unknowns),
            'refs': encoded(refs),
            'status': 'active',
        }
    columns = (
        'id',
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
        'refs',
        'status',
    )
    # Preserve the caller-owned transaction while making a validation rejection
    # atomic even for direct API callers. No uncommitted version is cache-bound.
    if not store.db.in_transaction:
        store.db.execute('BEGIN')
    store.db.execute('SAVEPOINT knowledge_projection_validation')
    try:
        cursor = store.db.execute(
            'INSERT INTO reusable_knowledge('
            + ','.join(columns)
            + ') VALUES('
            + ','.join('?' for _ in columns)
            + ')',
            tuple(data[k] for k in columns),
        )
        result = {'id': data['id'], 'revision': cursor.lastrowid, 'status': data['status']}
        if action != 'retire':
            from ..hybrid import index_text
            from ..embeddings import ProjectionTooLong

            row = store.db.execute(
                'SELECT * FROM reusable_knowledge WHERE revision=?', (cursor.lastrowid,)
            ).fetchone()
            projection = index_text(row)
            try:
                if projection_validator is not None:
                    projection_validator(projection)
                else:
                    # Sufficient bound for the pinned NFC byte-level BPE plus
                    # one EOS. Larger direct writes need the exact validator.
                    import unicodedata

                    cap = json.loads(
                        (Path(__file__).parent.parent / 'retrieval_encoder.json').read_text()
                    )['max_tokens']
                    if len(unicodedata.normalize('NFC', projection).encode()) + 1 > cap:
                        raise ValueError(
                            'knowledge_projection_requires_exact_validator: large direct writes require '
                            'the pinned encoder callback; no content was stored. Do not truncate conditions or unknowns.'
                        )
            except ProjectionTooLong as error:
                sizes = {
                    k: len(row[k].encode())
                    for k in ('question', 'text', 'use_hint', 'conditions', 'unknowns', 'params')
                }
                raise ValueError(
                    'knowledge_projection_exceeds_encoder_token_limit: field_bytes='
                    + json.dumps(sizes)
                    + '; narrow or split the knowledge question while preserving material conditions and unknowns. '
                    'No content was stored or silently truncated.'
                ) from error
        store.db.execute(
            'INSERT INTO knowledge_contract_basis VALUES(?,?)',
            (cursor.lastrowid, encoded(contract_basis)),
        )
    except BaseException:
        store.db.execute('ROLLBACK TO knowledge_projection_validation')
        store.db.execute('RELEASE knowledge_projection_validation')
        raise
    store.db.execute('RELEASE knowledge_projection_validation')
    if action != 'retire':
        from ..readout import pointer, size

        decision = {
            k: op.get(k)
            for k in ('question', 'text', 'conditions', 'use', 'unknowns', 'strength', 'depends_on')
        }
        decision['params'] = [{**p, 'source': pointer(p['source'])} for p in parameters]
        result['decision_bytes'] = size(decision)
        if result['decision_bytes'] > 3500:
            result[
                'readout_warning'
            ] = 'Long decision statement may require preview/paging. Retain material premises; move instance detail into cases or narrow/split the question instead of deleting conditions.'
    return result
