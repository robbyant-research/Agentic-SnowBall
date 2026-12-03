"""Commit validated memory updates and report the result of each publication group."""
from __future__ import annotations

import json
import sqlite3

from .. import decision_learning, library


class SelectionRejected(ValueError):
    def __init__(self, details):
        self.details = details
        super().__init__('Material selection rejected')


def resolve_reference(
    manager,
    ref,
    locals_,
    previous_refs,
    visible_cases,
    visible_knowledge,
    *,
    related_statement_versions=None,
):
    ref = dict(ref)
    typ = ref.get('type')
    if 'revision' in ref:
        raise ValueError('Host resolves revisions; do not supply revision')
    if typ == 'knowledge' and ref.get('relation') != 'related':
        raise ValueError(
            'Knowledge references require relation=related; navigation supplies no physical support'
        )
    if 'local' in ref:
        if (
            typ not in ('case', 'knowledge')
            or 'id' in ref
            or ref['local'] not in locals_
            or not ref['local'].startswith('c' if typ == 'case' else 'k')
        ):
            raise ValueError('Unknown or ambiguous local reference')
        identifier, revision = locals_[ref.pop('local')]
        ref.update(id=identifier, revision=revision)
    elif typ in ('case', 'knowledge'):
        versions = visible_cases if typ == 'case' else visible_knowledge
        if typ == 'knowledge':
            versions = dict(versions)
            for identifier, known_revision in (related_statement_versions or {}).items():
                versions[identifier] = max(versions.get(identifier, -1), known_revision)
        revision = versions.get(ref.get('id'))
        if revision is None:
            old = next(
                (
                    r
                    for r in previous_refs
                    if r['type'] == typ
                    and r['id'] == ref.get('id')
                    and {k: v for k, v in r.items() if k != 'revision'} == ref
                ),
                None,
            )
            if old is None:
                required_view = 'statement' if typ == 'knowledge' else 'detail'
                raise ValueError(
                    'Source must be actually delivered; inherited refs may only be preserved unchanged. '
                    + str(typ)
                    + '/'
                    + str(ref.get('id'))
                    + ' lacks complete '
                    + required_view
                    + ' permission in this transaction. '
                    + 'Use search_experience '
                    + json.dumps({'level': typ, 'ids': [ref.get('id')], 'view': required_view})
                    + ' and finish its pages. '
                    + 'Navigation/partial pages grant no source permission; related knowledge grants no support, pins, parameters or target modification.'
                )
            revision = old['revision']
        ref['revision'] = revision
    return ref


def publish(manager, args, *, select_defaults=True, emit=True, group_digest=None):
    if set(args) - {
        'expected_version',
        'answer',
        'default_knowledge',
        'history_refs',
        'memory_patch',
        'knowledge_ops',
        'processed',
        'dispositions',
        'decision_learning',
    }:
        raise ValueError('Unknown publication fields; obsolete work packets are not supported')
    if args.get('expected_version') != manager.version:
        raise ValueError('Stale material version')
    if (
        manager.session.current_observation
        and manager.session.current_observation['id'] != manager.observation_id
    ):
        raise ValueError('Current observation changed during management')
    answer = args.get('answer')
    if not isinstance(answer, str):
        raise ValueError('answer: string required; maximum1800 UTF-8 bytes')
    if len(answer.encode()) > 1800:
        raise ValueError('answer: ' + str(len(answer.encode())) + ' UTF-8 bytes; maximum1800 bytes')
    patches = args.get('memory_patch', [])
    ops = args.get('knowledge_ops', [])
    processed = args.get('processed', [])
    dispositions = args.get('dispositions', [])
    if not all(isinstance(v, list) for v in (patches, ops, processed, dispositions)):
        raise ValueError('Operations must be arrays')
    reference_issues = []
    for op_index, op in enumerate(ops):
        for issue in library.case_reference_issues(op.get('refs', [])):
            reference_issues.append(
                {**issue, 'path': f'knowledge_ops[{op_index}].' + issue['path']}
            )
    if reference_issues:
        raise ValueError(
            'Case references require relation and specific reason: ' + json.dumps(reference_issues)
        )
    defaults = args.get('default_knowledge', manager.default_ids)
    if (
        not isinstance(defaults, list)
        or len(defaults) > 12
        or len(set(defaults)) != len(defaults)
        or any(not isinstance(i, str) for i in defaults)
    ):
        raise ValueError('Default knowledge IDs required')
    histories = args.get('history_refs', manager.history_ids)
    if (
        not isinstance(histories, list)
        or len(histories) > 2
        or any(not isinstance(i, str) for i in histories)
        or len(set(histories)) != len(histories)
    ):
        raise ValueError('At most two distinct history knowledge IDs required')
    store = manager.session.store
    write_allowed = set(manager.allowed)
    if manager.purpose == 'prepare':
        write_allowed = {
            source
            for source in write_allowed
            if (
                row := store.db.execute('SELECT run FROM evidence WHERE id=?', (source,)).fetchone()
            )
            is not None
            and row['run'] != manager.session.episode
        }
    # A controller's completion claim can guide investigation but cannot
    # become physical support merely because its request was recorded.
    write_allowed = {
        source
        for source in write_allowed
        if not store.db.execute(
            "SELECT 1 FROM evidence WHERE id=? AND kind='policy_decision' AND json_extract(payload,'$.tool')='finish_task'",
            (source,),
        ).fetchone()
    }
    decisions = []
    updates = []
    locals_ = {}
    organized = {}
    required = dict(manager.targets)
    learning = []
    learning_issue = None
    with store.db:
        store._batch_depth += 1
        try:
            for patch_index, original in enumerate(patches):
                patch = dict(original)
                local = patch.pop('local', None)
                if local is not None:
                    import re

                    if (
                        not isinstance(local, str)
                        or not re.fullmatch(r'c[1-9][0-9]*', local)
                        or local in locals_
                    ):
                        raise ValueError('Unique local c1,c2 case handles required')
                if patch['op'] == 'new' and local is None:
                    raise ValueError('New case needs a local handle')
                navigation_tags = patch.pop('navigation', {})
                if (
                    not isinstance(navigation_tags, dict)
                    or set(navigation_tags) - {'object', 'part', 'operation'}
                    or any(
                        not isinstance(v, str) or not 0 < len(v) <= 100
                        for v in navigation_tags.values()
                    )
                ):
                    raise ValueError(
                        'navigation: object/part/operation must each be1..100 Unicode characters; labels do not certify success'
                    )
                if 'claim_revision' in patch:
                    raise ValueError('Host resolves claim revision')
                if patch.get('claim_id'):
                    if patch['claim_id'] not in manager.visible_revisions:
                        raise ValueError('Read case before updating')
                    patch['claim_revision'] = manager.visible_revisions[patch['claim_id']]
                patch = store.normalize_patch(patch)
                library.route(patch['kind'], patch['module'])
                if 'roles' in patch:
                    raise ValueError('Case role facets are host-derived; omit roles from a patch')
                if patch.get('epistemic') == 'telemetry_inferred':
                    obs = {
                        source
                        for source in patch['evidence']
                        if (
                            row := store.db.execute(
                                'SELECT kind FROM evidence WHERE id=?', (source,)
                            ).fetchone()
                        )
                        and row['kind'] == 'observation'
                    }
                    if not obs or not obs <= manager.seen_telemetry:
                        raise ValueError(
                            'telemetry_inferred requires exact EEF state actually delivered with body=ee/full in this transaction'
                        )
                if patch.get('epistemic') == 'visually_inferred':
                    obs = {
                        source
                        for source in patch['evidence']
                        if (
                            row := store.db.execute(
                                'SELECT kind FROM evidence WHERE id=?', (source,)
                            ).fetchone()
                        )
                        is not None
                        and row['kind'] == 'observation'
                    }
                    missing_views = obs - manager.seen_images
                    if missing_views:
                        missing_ids = ', '.join(sorted(missing_views))
                        raise ValueError(
                            f'New visual observations in memory_patch[{patch_index}] require '
                            f'delivered RGB for {missing_ids}. Read these views in this '
                            'transaction or use a knowledge operation for secondary reuse.'
                        )
                result = store.submit(
                    patch,
                    allowed_sources=write_allowed,
                    cutoff=manager.frontier,
                    dependencies=manager.request_dependencies,
                    episode=manager.session.episode,
                    visible_revisions=manager.visible_revisions,
                )
                if not result['accepted']:
                    raise ValueError(f'memory_patch[{patch_index}]: ' + result['reason'])
                facets = {
                    'entity': patch.get('observed_entity', 'unknown'),
                    'observable': patch.get('observable', 'unknown'),
                }
                facets.update(navigation_tags)
                arms = set()
                for source in patch['evidence']:
                    row = store.db.execute(
                        "SELECT payload FROM evidence WHERE id=? AND kind='receipt'", (source,)
                    ).fetchone()
                    if row:
                        arms.update(
                            json.loads(row[0]).get('plan', {}).get('trace', {}).get('arms', {})
                        )
                if arms:
                    facets['arm'] = 'both' if len(arms) > 1 else next(iter(arms))
                store.db.execute(
                    'INSERT INTO case_navigation VALUES(?,?,?,?)',
                    (result['revision'], patch['kind'], patch['module'], json.dumps(facets)),
                )
                decisions.append(result)
                required[result['claim_id']] = result['revision']
                if local:
                    locals_[local] = (result['claim_id'], result['revision'])
            visible_cases = {
                **manager.visible_revisions,
                **{d['claim_id']: d['revision'] for d in decisions},
            }
            visible_knowledge = dict(manager.visible_knowledge)
            for op_index, original in enumerate(ops):
                op = dict(original)
                local = op.pop('local', None)
                if local is not None:
                    import re

                    if (
                        op.get('op') != 'add'
                        or not re.fullmatch(r'k[1-9][0-9]*', local)
                        or local in locals_
                    ):
                        raise ValueError('Unique k1,k2 handles only for added knowledge')
                previous = []
                if op.get('op') != 'add':
                    known = (
                        {**manager.selectable_knowledge, **manager.visible_knowledge}
                        if op.get('op') == 'append_refs'
                        else manager.visible_knowledge
                    )
                    row = store.db.execute(
                        'SELECT refs FROM reusable_knowledge WHERE id=? AND revision=?',
                        (op.get('id'), known.get(op.get('id'))),
                    ).fetchone()
                    if row:
                        previous = json.loads(row['refs'])
                if 'expected_revision' in op:
                    raise ValueError('Host resolves knowledge revision')
                op['refs'] = [
                    manager._resolve_ref(
                        r,
                        locals_,
                        previous,
                        visible_cases,
                        visible_knowledge,
                        related_statement_versions=manager.read_knowledge_versions,
                    )
                    for r in op.get('refs', [])
                ]
                if op.get('op') != 'append_refs':
                    op['params'] = [
                        {
                            **param,
                            'source': next(
                                (
                                    ref
                                    for ref in op['refs']
                                    if ref.get('id') == param.get('source')
                                    or locals_.get(param.get('source'))
                                    == (ref.get('id'), ref.get('revision'))
                                ),
                                None,
                            ),
                        }
                        for param in op.get('params', [])
                    ]
                try:
                    update = library.publish_knowledge(
                        store,
                        op,
                        allowed=write_allowed,
                        visible_cases=visible_cases,
                        visible_knowledge={**manager.selectable_knowledge, **visible_knowledge}
                        if op.get('op') == 'append_refs'
                        else visible_knowledge,
                        related_statement_versions=manager.read_knowledge_versions,
                        related_scope={
                            'case_at': manager.revision,
                            'knowledge_at': manager.knowledge_revision,
                            'profile': manager.session.perception.name,
                            'snapshot': {
                                'cases': {
                                    **getattr(manager, 'own_cases', {}),
                                    **{d['claim_id']: d['revision'] for d in decisions},
                                },
                                'knowledge': {
                                    **getattr(manager, 'own_knowledge', {}),
                                    **{u['id']: u['revision'] for u in updates},
                                },
                            },
                        },
                        dependencies=manager.request_dependencies,
                        frontier=manager.frontier,
                        projection_validator=manager._validate_knowledge_projection,
                    )
                except ValueError as error:
                    raise ValueError(f'knowledge_ops[{op_index}]: {error}') from error
                updates.append(update)
                visible_knowledge[update['id']] = update['revision']
                if local:
                    locals_[local] = (update['id'], update['revision'])
                if op['op'] == 'retire':
                    continue
                for ref in op['refs']:
                    if (
                        ref['type'] != 'case'
                        or visible_cases.get(ref['id']) != ref['revision']
                        or ref['id'] not in required
                    ):
                        continue
                    slot = organized.setdefault(
                        ref['id'],
                        {
                            'revision': ref['revision'],
                            'action': 'linked',
                            'knowledge_revisions': [],
                            'reason': 'Referenced by committed knowledge; relation and qualification are in exact knowledge refs.',
                        },
                    )
                    slot['knowledge_revisions'].append(update)
            for item in dispositions:
                identifier = item['case']
                if identifier in locals_ and not identifier.startswith('c'):
                    raise ValueError('Case disposition cannot reference a knowledge handle')
                identifier, revision = locals_.get(
                    identifier, (identifier, visible_cases.get(identifier))
                )
                if revision is None:
                    raise ValueError('Disposition requires actually read case version')
                if identifier in organized:
                    raise ValueError(
                        'Case cannot be both linked and kept/deferred or disposed twice'
                    )
                if (
                    item['action'] not in ('keep', 'defer')
                    or not isinstance(item.get('reason'), str)
                    or not item['reason'].strip()
                ):
                    raise ValueError('Keep/defer requires a concrete reason')
                organized[identifier] = {
                    'revision': revision,
                    'action': item['action'],
                    'knowledge_revisions': [],
                    'reason': item['reason'],
                }
            if any(
                identifier not in organized or organized[identifier]['revision'] != revision
                for identifier, revision in required.items()
            ):
                raise ValueError(
                    'Every new/targeted case version needs knowledge linkage or keep/defer disposition'
                )
            for identifier, item in organized.items():
                store.db.execute(
                    'INSERT INTO case_disposition(request_id,case_id,case_revision,action,knowledge_revisions,reason) VALUES(?,?,?,?,?,?)',
                    (
                        manager.request_id,
                        identifier,
                        item['revision'],
                        item['action'],
                        json.dumps(item['knowledge_revisions']),
                        item['reason'],
                    ),
                )
            cards = None
            history_cards = None
            if select_defaults:
                defaults = [
                    locals_.get(identifier, (identifier, None))[0] for identifier in defaults
                ]
                # Selecting an existing record must follow an actual read, not a guessed ID.
                selectable = {**getattr(manager, 'selectable_knowledge', {}), **visible_knowledge}
                missing = (
                    set(defaults) - set(manager.default_ids) - selectable.keys()
                    if 'default_knowledge' in args
                    else set()
                )
                if missing:
                    gaps = []
                    for identifier in defaults:
                        if identifier not in missing:
                            continue
                        row = library.latest_knowledge(
                            store,
                            identifier,
                            manager.revision,
                            manager.knowledge_revision,
                            manager.frontier,
                        )
                        gap = {
                            'id': identifier,
                            'revision': row['revision'] if row else None,
                            'state': 'not_visible' if row is None else 'statement_not_read',
                        }
                        for (
                            layer,
                            read_id,
                            revision,
                            read_view,
                            view_digest,
                        ), pages in manager.read_pages.items():
                            if (
                                layer == 'knowledge'
                                and read_id == identifier
                                and row is not None
                                and revision == row['revision']
                            ):
                                end = 0
                                for offset, fragment in sorted(pages.items()):
                                    if offset != end:
                                        break
                                    end += len(fragment)
                                gap.update(state='partial_' + read_view, contiguous_characters=end)
                        gaps.append(gap)
                    raise ValueError(
                        'Default selection missing complete statements: ' + json.dumps(gaps)
                    )
                knowledge_at = manager.knowledge_revision
                case_at = manager.revision
                overlay = {
                    'cases': {
                        **getattr(manager, 'own_cases', {}),
                        **{d['claim_id']: d['revision'] for d in decisions},
                    },
                    'knowledge': {
                        **getattr(manager, 'own_knowledge', {}),
                        **{u['id']: u['revision'] for u in updates},
                    },
                }
                cards = library.read_knowledge(
                    store,
                    '',
                    context=manager.session.context,
                    dependencies=manager.session.dependencies,
                    ids=defaults,
                    limit=12,
                    at=knowledge_at,
                    case_at=case_at,
                    frontier=manager.frontier,
                    snapshot=overlay,
                )
                approved = {**manager.default_versions, **selectable}
                if 'default_knowledge' in args and any(
                    approved.get(card['id']) != card['revision'] for card in cards
                ):
                    raise ValueError('Default selection cannot absorb an unread knowledge version')
                history_cards = (
                    library.read_knowledge(
                        store,
                        '',
                        context=manager.session.context,
                        dependencies=manager.session.dependencies,
                        ids=histories,
                        limit=2,
                        at=knowledge_at,
                        case_at=case_at,
                        frontier=manager.frontier,
                        snapshot=overlay,
                    )
                    if histories
                    else []
                )
                history_approved = (
                    manager.read_knowledge_versions
                    if 'history_refs' in args
                    else manager.history_versions
                )
                rejected = []
                legal_defaults = []
                legal_history = []
                overlap = set(defaults) & set(histories)

                def qualification(card):
                    return {
                        k: card.get(k)
                        for k in (
                            'id',
                            'revision',
                            'status',
                            'strength',
                            'support_cases',
                            'default_eligible',
                            'applicability',
                            'source_contested',
                            'source_revised',
                            'related_warnings',
                            'counter_cases',
                        )
                    }

                for identifier in defaults:
                    card = next((c for c in cards if c['id'] == identifier), None)
                    if 'default_knowledge' not in args:
                        if (
                            card is not None
                            and card['default_eligible']
                            and manager.default_versions.get(identifier) == card['revision']
                            and identifier not in overlap
                        ):
                            legal_defaults.append(card)
                        continue
                    if card is None:
                        rejected.append(
                            {'id': identifier, 'selection': 'default', 'reason': 'not_visible'}
                        )
                    elif not card['default_eligible'] or identifier in overlap:
                        rejected.append(
                            {
                                'selection': 'default',
                                'reason': 'overlap'
                                if identifier in overlap
                                else 'not_default_eligible',
                                'qualification': qualification(card),
                            }
                        )
                    else:
                        legal_defaults.append(card)
                for identifier in histories:
                    card = next((c for c in history_cards if c['id'] == identifier), None)
                    if 'history_refs' not in args:
                        if (
                            card is not None
                            and manager.history_versions.get(identifier) == card['revision']
                            and card['status'] == 'active'
                            and card['strength'] != 'hypothesis'
                            and (card['support_cases'] or card['strength'] == 'configuration')
                            and not card['default_eligible']
                            and identifier not in overlap
                        ):
                            legal_history.append(card)
                        continue
                    if card is None:
                        rejected.append(
                            {
                                'id': identifier,
                                'selection': 'history',
                                'reason': 'not_visible_or_unread_local_handle',
                            }
                        )
                    elif (
                        history_approved.get(identifier) != card['revision']
                        or card['status'] != 'active'
                        or card['strength'] == 'hypothesis'
                        or not (card['support_cases'] or card['strength'] == 'configuration')
                        or card['default_eligible']
                        or identifier in overlap
                    ):
                        rejected.append(
                            {
                                'selection': 'history',
                                'reason': 'requires_exact_read_active_supported_nonhypothesis_ineligible_version_without_overlap',
                                'actually_read_revision': history_approved.get(identifier),
                                'qualification': qualification(card),
                            }
                        )
                    else:
                        legal_history.append(card)
                if rejected:
                    forecast = manager._selection_forecast(
                        legal_defaults, legal_history, material_version=manager.version + 1
                    )
                    raise SelectionRejected(
                        {
                            'items': rejected,
                            'legal_subset_forecast': forecast,
                            'retained_defaults': manager.default_ids,
                            'retained_history_refs': manager.history_ids,
                            'repair': 'Resubmit only the selection component; no automatic filtering or demotion. Fully read supported nonhypothesis historical entries may be explicitly selected as history_refs, never as default knowledge.',
                        }
                    )
                cards = legal_defaults
                history_cards = legal_history
                # Prefix packing chooses complete statements that fit; selection is not erased by an inline budget.
            for item in processed:
                receipt = item['receipt_id']
                data = store.evidence_payload(receipt)
                source = store.db.execute(
                    "SELECT run FROM evidence WHERE id=? AND kind='receipt'", (receipt,)
                ).fetchone()
                if source is None:
                    raise ValueError('Processing requires an exact receipt')
                post = store.db.execute(
                    "SELECT id FROM evidence WHERE run=? AND kind='observation' AND json_extract(payload,'$.after_receipt')=? ORDER BY sequence LIMIT 1",
                    (source['run'], receipt),
                ).fetchone()
                if (
                    not post
                    or not {receipt, data.get('before_observation'), post['id']} <= write_allowed
                ):
                    raise ValueError(
                        'Processing requires delivered complete before/receipt/post sources'
                    )
                if item['disposition'] not in ('case', 'knowledge', 'no_lesson'):
                    raise ValueError('Unknown processing disposition')
                store.db.execute(
                    'INSERT OR REPLACE INTO processed_intervals VALUES(?,?,?)',
                    (receipt, manager.request_id, item['disposition']),
                )
            if args.get('decision_learning'):
                # Optional research material may fail independently. It can
                # never survive a failed case/K group or stall its seal.
                if not store.db.in_transaction:
                    store.db.execute('BEGIN')
                store.db.execute('SAVEPOINT decision_learning')
                try:
                    operations = args['decision_learning']
                    if any(
                        'knowledge' in op and not isinstance(op['knowledge'], str)
                        for op in operations
                    ):
                        raise ValueError('Decision question knowledge identifier must be a string')
                    foreign = getattr(manager, 'foreign_decision_knowledge', set())
                    if any(op.get('knowledge') in foreign for op in operations):
                        raise ValueError(
                            'Publish the related knowledge update and its question in one group'
                        )
                    learning = decision_learning.apply_publication(
                        manager,
                        operations,
                        locals_,
                        {
                            **manager.read_knowledge_versions,
                            **{u['id']: u['revision'] for u in updates},
                        },
                    )
                except (KeyError, TypeError, ValueError, sqlite3.IntegrityError) as error:
                    store.db.execute('ROLLBACK TO decision_learning')
                    learning_issue = str(error)
                finally:
                    store.db.execute('RELEASE decision_learning')
            if group_digest is not None:
                store.db.execute(
                    'INSERT INTO publication_groups VALUES(?,?,?)',
                    (
                        manager.request_id,
                        group_digest,
                        json.dumps(
                            {
                                'memory_updates': decisions,
                                'knowledge_updates': updates,
                                'case_dispositions': organized,
                                'local_handles': locals_,
                                **({'decision_learning': learning} if learning else {}),
                                **(
                                    {'decision_learning_issue': learning_issue}
                                    if learning_issue
                                    else {}
                                ),
                            },
                            ensure_ascii=False,
                        ),
                    ),
                )
        finally:
            store._batch_depth -= 1
    if manager.purpose == 'prepare' and (
        decisions or updates or organized or group_digest is not None
    ):
        manager._retire_prepare_layouts('publication_changed_scope')
    if cards is not None:
        if 'default_knowledge' in args:
            manager.default_ids = [card['id'] for card in cards]
            manager.default_versions = {card['id']: card['revision'] for card in cards}
        if 'history_refs' in args:
            manager.history_ids = [card['id'] for card in history_cards]
            manager.history_versions = {card['id']: card['revision'] for card in history_cards}
    manager.version += 1
    manager.prepared = True
    result = {
        'status': 'PASS',
        'version': manager.version,
        'answer': answer,
        'memory_updates': decisions,
        'knowledge_updates': updates,
        'default_knowledge': cards or [],
        'case_dispositions': organized,
        'processed': processed,
        'local_handles': locals_,
        'action_effect': 'none; policy alone chooses actions',
    }
    if learning:
        result['decision_learning'] = learning
    if learning_issue:
        result['decision_learning_issue'] = learning_issue
    if emit:
        publication = manager.session.trace.event(
            'manager_publication',
            {
                **result,
                'purpose': manager.purpose,
                'question': manager.question,
                'provided_sources': sorted(manager.allowed),
                'seen_RGB': sorted(manager.seen_images),
                'case_revision_at_request': manager.revision,
                'knowledge_revision_at_request': manager.knowledge_revision,
                'source_frontier': manager.frontier,
                'default_ids': manager.default_ids,
                'history_ids': manager.history_ids,
                'history_versions': manager.history_versions,
                'source_observation_id': manager.observation_id,
            },
        )
        manager.publication = publication['id']
        result['publication'] = publication['id']
        if manager.purpose == 'review' and answer:
            from ..leads import add

            with store.db:
                add(
                    store,
                    publication,
                    {
                        'question': manager.question,
                        'answer': answer,
                        'review_publication': publication['id'],
                        'source_refs': sorted(manager.allowed),
                        'qualification': 'Manager interpretation; not adopted action or observed success',
                    },
                )
    else:
        result['publication'] = None
    return result, True
