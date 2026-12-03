"""Select, render, and track the experience materials offered by the manager."""
from __future__ import annotations

import copy
import hashlib
import json

from .. import decision_learning, library, readout
from ..contracts import amendment_view, current_contract


def retire_preparation_layouts(manager, reason):
    if getattr(manager, 'purpose', None) != 'prepare':
        return
    cards = getattr(manager, '_prepare_layout_cards', {})
    if cards or getattr(manager, '_prepare_layout_disabled', None) != reason:
        manager._prepare_layout_signature = None
    cards.clear()
    manager._prepare_layout_disabled = reason
    manager._prepare_layout_visible_rev = None


def consider_preparation_layout(manager, record, *, complete=False):
    """Cache only already-admitted statements; navigation can only withdraw a row."""
    try:
        if getattr(manager, 'purpose', None) != 'prepare':
            return
        cards = getattr(manager, '_prepare_layout_cards', None)
        if cards is None or getattr(manager, '_prepare_layout_disabled', None):
            return
        identifier = record.get('id')
        revision = record.get('revision')
        if not isinstance(identifier, str) or type(revision) is not int:
            return
        old = cards.get(identifier)
        if (
            old is not None
            and revision >= old['revision']
            and (revision > old['revision'] or record.get('default_eligible') is False)
        ):
            cards.pop(identifier)
            manager._prepare_layout_visible_rev = None
            manager._prepare_layout_signature = None
        if (
            complete
            and record.get('default_eligible') is True
            and manager.read_knowledge_versions.get(identifier) == revision
            and identifier not in cards
        ):
            from ..preparation import knowledge_for_decision

            normalized = readout.statement(record)
            cards[identifier] = copy.deepcopy(knowledge_for_decision(normalized))
            if 'family' in normalized:
                cards[identifier]['family'] = normalized['family']  # Navigation uses it too.
            manager._prepare_layout_visible_rev = None
            manager._prepare_layout_signature = None
            if len(cards) > 12:
                cards.pop(next(iter(cards)))
    except Exception:
        manager._retire_prepare_layouts('feedback_error')
        return


def add_preparation_feedback(manager, result, budget):
    """Pure packing predictions within the existing source-result budget; no store reads."""
    try:
        context = getattr(manager, '_prepare_layout_context', None)
        if (
            getattr(manager, 'purpose', None) != 'prepare'
            or context is None
            or type(budget) is not int
            or budget < 1
        ):
            return result
        from ..preparation import pack
        from ..readout import size

        cards = list(manager._prepare_layout_cards.values())
        basis = [[r['id'], r['revision']] for r in cards]
        if (
            not cards
            and not manager._prepare_layout_disabled
            and getattr(manager, '_prepare_layout_last_shown_rev', None) is None
        ):
            return result
        base = copy.deepcopy(context['base'])
        base['version'] = manager.version + 1
        rows = []
        if not manager._prepare_layout_disabled:
            for first in range(len(cards)):
                order = [cards[first]] + [r for i, r in enumerate(cards) if i != first]
                packet = pack(
                    base,
                    order,
                    context['episodes'],
                    context['amendments'],
                    decision_question=context.get('decision_question'),
                )
                indices = {r['id']: i for i, r in enumerate(cards)}
                rows.append(
                    [
                        first,
                        [indices[k['id']] for k in packet['knowledge']],
                        bool(packet['episode_candidates']),
                        packet['packing']['experience_serialized_bytes'],
                    ]
                )
        episode = context['episodes'][:1]
        scope = hashlib.sha256(
            json.dumps(
                {
                    'base': base,
                    'episodes': context['episodes'],
                    'amendments': context['amendments'],
                    'decision_question': context.get('decision_question'),
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode()
        ).hexdigest()
        table = {
            'scope': scope,
            'material_version': base['version'],
            'basis': basis,
            'episode': [[e['id'], e['revision']] for e in episode],
            'rows': rows,
        }
        if manager._prepare_layout_disabled or not cards:
            table['unavailable'] = manager._prepare_layout_disabled or 'no_admitted_candidates'
        digest = hashlib.sha256(
            json.dumps(table, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        if digest == manager._prepare_layout_signature:
            return result
        table = {'rev': manager._prepare_layout_rev + 1, **table}
        trial = {**result, 'preparation_layouts': table}
        if size(table) > 3072 or size(trial) > budget:
            # Absence is the explicit MODE contract: no current prediction. Never cut source fields.
            manager._prepare_layout_visible_rev = None
            manager._prepare_layout_unavailable_reason = 'result_budget'
            return result
        manager._prepare_layout_unavailable_reason = None
        manager._prepare_layout_rev += 1
        manager._prepare_layout_signature = digest
        manager._prepare_layout_visible_rev = manager._prepare_layout_rev if rows else None
        manager._prepare_layout_visible_version = base['version'] if rows else None
        manager._prepare_layout_last_shown_rev = manager._prepare_layout_rev
        return trial
    except Exception:
        manager._retire_prepare_layouts('feedback_error')
        return result


def prefix_sources(manager):
    from ..episodes import read as read_episodes

    store = manager.session.store
    case_at = (
        manager.session.frozen_revision
        if manager.session.frozen_revision is not None
        else store.revision
    )
    frontier = (
        manager.frontier if hasattr(manager, 'frontier') else manager.session.source_frontier()
    )
    key = (case_at, tuple(sorted(frontier.items())))
    if store.db.in_transaction:
        nav = library.navigation(store, at=case_at, frontier=frontier)
    elif manager._navigation_cache is None or manager._navigation_cache[0] != key:
        manager._navigation_cache = (key, library.navigation(store, at=case_at, frontier=frontier))
        nav = manager._navigation_cache[1]
    else:
        nav = manager._navigation_cache[1]
    episodes = read_episodes(
        store,
        task=manager.session.context['task'],
        frontier=manager.session.source_frontier(),
        limit=1,
        exclude_run=manager.session.episode,
        dependencies=manager.session.dependencies,
        contract_id=current_contract(manager.session),
        process_only=True,
    )
    return episodes, nav


def material_scope(manager):
    def digest(value):
        return hashlib.sha256(
            json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()

    return {
        'version': manager.version,
        'case_revision': manager.session.frozen_revision
        if manager.session.frozen_revision is not None
        else manager.session.store.revision,
        'knowledge_revision': manager.session.frozen_knowledge_revision
        if manager.session.frozen_knowledge_revision is not None
        else manager.session.store.db.execute(
            'SELECT COALESCE(MAX(revision),0) FROM reusable_knowledge'
        ).fetchone()[0],
        'source_frontier_sha256': digest(manager.session.source_frontier()),
        'dependencies_sha256': digest(manager.session.dependencies),
        'context_sha256': digest(manager.session.context),
        'observation_id': manager.session.current_observation['id']
        if manager.session.current_observation
        else None,
    }


def render_materials(manager):
    store = manager.session.store
    frontier = manager.session.source_frontier()

    def read(ids, limit):
        return (
            library.read_knowledge(
                store,
                '',
                context=manager.session.context,
                dependencies=manager.session.dependencies,
                ids=ids,
                limit=limit,
                at=manager.session.frozen_knowledge_revision,
                case_at=manager.session.frozen_revision,
                frontier=frontier,
            )
            if ids
            else []
        )

    cards = read(manager.default_ids, 12)
    history = read(manager.history_ids, 2)
    eligible = [
        c
        for c in cards
        if c['default_eligible'] and manager.default_versions.get(c['id']) == c['revision']
    ]
    retained = [
        c
        for c in history
        if manager.history_versions.get(c['id']) == c['revision']
        and c['status'] == 'active'
        and c['strength'] != 'hypothesis'
        and (c['support_cases'] or c['strength'] == 'configuration')
        and not c['default_eligible']
    ]
    episodes, nav = manager._prefix_sources()
    from ..readout import statement

    packet = manager._prefix_packet([statement(c) for c in eligible], episodes, nav, retained)
    missing = {
        i: 'qualification_or_selected_revision_changed'
        for i in set(manager.default_ids) - {c['id'] for c in eligible}
    }
    missing.update(
        {
            i: 'qualification_or_selected_revision_changed'
            for i in set(manager.history_ids) - {c['id'] for c in retained}
        }
    )
    return packet, episodes, missing


def material_delivery(manager):
    from ..preparation import delivery_manifest

    packet, episodes, missing = manager._render_materials()
    defaults = [{'id': i, 'revision': manager.default_versions[i]} for i in manager.default_ids]
    history = [{'id': i, 'revision': manager.history_versions[i]} for i in manager.history_ids]
    result = delivery_manifest(packet, defaults, history, episodes)
    carry = decision_learning.navigation(getattr(manager, 'decision_question', None))
    if carry:
        result['decision_question'] = {
            'id': carry['id'],
            'delivery': 'navigation' if packet.get('decision_question') == carry else 'omitted',
        }
    for row in result['default_pool'] + result['history_refs']:
        if row['id'] in missing:
            row['reason'] = missing[row['id']]
    result['render_scope'] = manager.material_scope()
    unavailable = getattr(manager, '_prepare_layout_disabled', None) or getattr(
        manager, '_prepare_layout_unavailable_reason', None
    )
    if getattr(manager, '_prepare_layout_last_shown_rev', None) is not None or unavailable:
        result['preparation_layout_feedback'] = {
            'last_shown_rev': getattr(manager, '_prepare_layout_last_shown_rev', None),
            'current': manager._prepare_layout_visible_rev is not None
            and getattr(manager, '_prepare_layout_visible_version', None) == packet['version'],
        }
        if unavailable:
            result['preparation_layout_feedback']['unavailable'] = unavailable
    return result


def forecast_selection(manager, defaults, history, *, material_version=None):
    from ..preparation import delivery_manifest
    from ..readout import statement

    episodes, nav = manager._prefix_sources()
    packet = manager._prefix_packet(
        [statement(c) for c in defaults], episodes, nav, history, material_version=material_version
    )
    return {
        **delivery_manifest(packet, defaults, history, episodes),
        'prediction': True,
        'based_on_default_ids': [c['id'] for c in defaults],
        'based_on_history_ids': [c['id'] for c in history],
        'render_scope': {**manager.material_scope(), 'version': packet['version']},
        'submitted': False,
    }


def prefix_packet(manager, knowledge, episodes, navigation, history=(), *, material_version=None):
    from ..preparation import pack, add_history

    carry = decision_learning.navigation(getattr(manager, 'decision_question', None))
    packet = pack(
        {
            'version': manager.version if material_version is None else material_version,
            'case_routes': [
                {k: r[k] for k in ('domain', 'family', 'cases')} for r in navigation['case_counts']
            ],
            'task_contract_ref': manager.session.task_specification['id']
            if manager.session.task_specification
            else None,
            'interpretation': 'Conditional IF material, not current state. Index is a hint, not exhaustive; query cases for finer historical detail.',
            'episode_start_reference': manager.session.body_prior['data'].get(
                'episode_start_reference'
            )
            if manager.session.body_prior
            else None,
        },
        knowledge,
        episodes,
        amendment_view(manager.session),
        decision_question=carry,
    )
    return add_history(packet, history)
