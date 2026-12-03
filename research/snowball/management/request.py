"""Assemble the initial evidence and experience packet for one manager request."""

import copy

from .. import decision_learning, library
from ..contracts import amendment_view, current_contract


def initial_request(manager, question, purpose, targets, *, learn_decision):
    """Freeze the first packet after the manager establishes its read frontier."""
    pending_catalog_page = None
    initial = {
        'purpose': purpose,
        'question': question,
        'task': manager.session.task_instruction,
        'expected_version': manager.version,
        'perception_profile': manager.session.perception.name,
        'case_revision': manager.revision,
        'knowledge_revision': manager.knowledge_revision,
        'navigation': library.navigation(
            manager.session.store, at=manager.revision, frontier=manager.frontier
        ),
        'body_config_ref': manager.session.body_prior['id'] if manager.session.body_prior else None,
        'task_contract_ref': manager.session.task_specification['id']
        if manager.session.task_specification
        else None,
        'operator_clarifications': amendment_view(manager.session),
        'active_knowledge_ids': manager.default_ids,
    }
    if purpose == 'prepare':
        from ..episodes import previous_for_consolidation

        previous = previous_for_consolidation(manager.session.store, manager.session.episode)
        manager.decision_question = decision_learning.upcoming(manager.session, manager.frontier)
        if manager.decision_question:
            initial['decision_question_carry'] = decision_learning.navigation(
                manager.decision_question
            )
        initial['processing_episode'] = manager.session.episode
        initial['previous_episode_to_consolidate'] = previous
        initial[
            'cost_scope'
        ] = 'All calls use this processing episode manager allowance, including optional prior-source consolidation; no previous ledger is changed.'
    if (
        purpose != 'prepare'
        and manager.previous_result is not None
        and manager.previous_result['logical_episode'] == manager.session.episode
        and manager.previous_result['perception_profile'] == manager.session.perception.name
    ):
        initial['previous_manager_result'] = {
            **manager.previous_result,
            'current_read_view': {
                'case_revision': manager.revision,
                'knowledge_revision': manager.knowledge_revision,
            },
        }
        from ..readout import size

        initial['previous_manager_result_bytes'] = size(initial['previous_manager_result'])
    if manager.history_ids:
        initial['selected_history_refs'] = [
            {'id': i, 'revision': manager.history_versions[i]} for i in manager.history_ids
        ]
    # A bounded direct read replaces repeated discovery of already organized material.
    # This delivers statements, not raw observations or permission to cite physical evidence.
    first_read = manager._search(
        {
            'question': question if purpose != 'prepare' else manager.session.task_instruction,
            'view': 'statement',
            'limit': 2,
        }
    )
    initial['relevant_knowledge'] = first_read['records']
    if first_read.get('navigation'):
        initial['knowledge_navigation'] = first_read['navigation']
    if first_read.get('candidate_continuation'):
        initial['knowledge_candidates_continuation'] = first_read['candidate_continuation']
    manager._admit({'records': initial['relevant_knowledge']})
    from ..episodes import read as read_episodes

    initial['episode_candidates'] = read_episodes(
        manager.session.store,
        task=manager.session.context['task'],
        frontier=manager.frontier,
        limit=1,
        exclude_run=manager.session.episode,
        dependencies=manager.request_dependencies,
        contract_id=current_contract(manager.session),
        process_only=True,
    )
    counts = {}
    for row in manager.session.store.db.execute(
        'SELECT DISTINCT id FROM reusable_knowledge WHERE revision<=?',
        (manager.knowledge_revision,),
    ):
        item = library.latest_knowledge(
            manager.session.store,
            row['id'],
            manager.revision,
            manager.knowledge_revision,
            manager.frontier,
        )
        if item is not None and item['status'] == 'active':
            counts[(item['domain'], item['family'])] = (
                counts.get((item['domain'], item['family']), 0) + 1
            )
    for item in initial['navigation']['case_counts']:
        item['knowledge_items'] = counts.get((item['domain'], item['family']), 0)
    initial['navigation']['knowledge_only_families'] = [
        {'domain': d, 'family': f, 'knowledge_items': n}
        for (d, f), n in sorted(counts.items())
        if not any(
            c['domain'] == d and c['family'] == f for c in initial['navigation']['case_counts']
        )
    ]
    if purpose == 'prepare':
        known = [
            r
            for r in initial['relevant_knowledge']
            if r.get('default_eligible')
            and (r.get('complete_record') or r.get('statement_complete'))
        ]
        forecast = manager._prefix_packet(
            known, initial['episode_candidates'], initial['navigation']
        )
        from ..readout import size

        initial['decision_packet_forecast'] = {
            'based_on_supplied_knowledge_ids': [r['id'] for r in known],
            'complete_knowledge_ids': [r['id'] for r in forecast['knowledge']],
            'navigation_knowledge_ids': [r['id'] for r in forecast['memory_index']],
            'experience_limit_bytes': forecast['packing']['limit_bytes'],
            'experience_serialized_bytes': forecast['packing']['experience_serialized_bytes'],
            'episode_candidate_bytes': size(forecast['episode_candidates']),
            'max_inline_knowledge': 2,
            'qualification': 'Forecast for supplied candidates, not a selection mandate; different chosen cards may fit differently. Unseen IDs are not decision input.',
        }
        manager._prepare_layout_context = {
            'base': {
                k: copy.deepcopy(v)
                for k, v in forecast.items()
                if k
                not in (
                    'knowledge',
                    'memory_index',
                    'episode_candidates',
                    'episode_index',
                    'operator_clarifications',
                    'packing',
                    'history_index',
                )
            },
            'episodes': copy.deepcopy(initial['episode_candidates']),
            'amendments': copy.deepcopy(forecast['operator_clarifications']),
            'decision_question': decision_learning.navigation(manager.decision_question),
        }
        history = [
            r
            for r in initial['relevant_knowledge']
            if r.get('default_eligible') is False
            and r.get('status') == 'active'
            and r.get('strength') != 'hypothesis'
            and (r.get('support_cases') or r.get('strength') == 'configuration')
            and manager.read_knowledge_versions.get(r['id']) == r['revision']
        ]
        if history:
            initial['history_reference_forecast'] = manager._selection_forecast(
                known, history[:2], material_version=manager.version + 1
            )
    if purpose != 'prepare':
        initial['current_observation_ref'] = manager.observation_id
        data = (manager.session.current_observation or {}).get('data', {})
        initial['control_elapsed_s'] = data.get('control_elapsed_s')
        initial['current_attachment_declarations'] = manager.session.attachment
        if manager.session.episode in manager.frontier:
            initial['recent_intervals'] = manager._intervals(
                manager.session.episode, limit=2, recent=True, unprocessed=False
            )
            initial['unprocessed'] = manager._intervals(manager.session.episode, limit=2)
            first = {r['receipt'] for r in initial['unprocessed']['intervals']}
            initial['recent_intervals']['intervals'] = [
                r for r in initial['recent_intervals']['intervals'] if r['receipt'] not in first
            ]
            initial['episode_index'] = manager._episode_index()
        if getattr(manager.session, 'episode_ended', False):
            from ..episodes import read as read_episodes

            initial['terminal_episode'] = read_episodes(
                manager.session.store,
                ids=[manager.session.episode],
                frontier=manager.frontier,
                limit=1,
            )
            if purpose == 'learn':
                if manager.session.terminal_body_return and initial['terminal_episode']:
                    from ..experience.body_return import read_at_completion

                    terminal = initial['terminal_episode'][0]
                    displacement = read_at_completion(
                        manager.session.store,
                        run=manager.session.episode,
                        chain=terminal['trace_entry']['chain'],
                        configuration=initial['body_config_ref'],
                        through=manager.frontier[manager.session.episode],
                    )
                    if displacement is not None:
                        terminal['end_effector_displacement_from_start'] = displacement
                initial['process_timeline'] = manager._process_timeline(
                    manager.session.episode, 0, manager.frontier[manager.session.episode]
                )
                catalog = manager._catalog(
                    manager.session.episode,
                    0,
                    through=manager.frontier[manager.session.episode],
                    unprocessed=False,
                )
                if catalog is not None and catalog['next_after'] is None:
                    initial['interval_catalog'] = catalog
                    initial.pop('recent_intervals', None)
                    initial.pop('unprocessed', None)
                elif getattr(manager.session, 'terminal_catalog_page', False):
                    pending_catalog_page = catalog
    if purpose == 'learn':
        from ..leads import pending

        initial['review_followups'] = pending(
            manager.session.store, manager.session.episode, manager.frontier
        )
        batch = manager._case_batch(targets)
        initial['case_batch'] = batch['records']
        if batch.get('selection_continuation'):
            initial['case_batch_continuation'] = batch['selection_continuation']
        manager.targets = {c['id']: c['revision'] for c in initial['case_batch']}
        families = {(c['domain'], c['family']) for c in initial['case_batch']}
        candidates = []
        family_navigation = []
        for domain, family in sorted(families):
            # A specific question carries relation text, not a generic match-all archive.
            questions = ' '.join(
                c['text'][:120]
                for c in initial['case_batch']
                if (c['domain'], c['family']) == (domain, family)
            )
            found = manager._search(
                {
                    'question': questions or manager.question,
                    'domain': domain,
                    'family': family,
                    'limit': 2,
                    'budget_bytes': 3500,
                    'view': 'statement',
                    'track_delivery': False,
                }
            )
            candidates.extend(found['records'])
            if found.get('navigation') or found.get('candidate_continuation'):
                family_navigation.append(
                    {
                        'domain': domain,
                        'family': family,
                        'entries': found.get('navigation', []),
                        **(
                            {'candidate_continuation': found['candidate_continuation']}
                            if found.get('candidate_continuation')
                            else {}
                        ),
                    }
                )
        delivered = {r['id'] for r in initial['relevant_knowledge']}
        initial['same_family_knowledge'] = [r for r in candidates if r['id'] not in delivered]
        if family_navigation:
            initial['same_family_navigation'] = family_navigation
        manager._admit({'records': initial['same_family_knowledge']})
        from ..readout import note_delivery

        note_delivery(
            manager.session, manager.retrieval_owner, {'records': initial['same_family_knowledge']}
        )
        if learn_decision:
            manager.decision_attempts = decision_learning.attempts(
                manager.session, manager.frontier
            )
            if manager.decision_attempts:
                initial['decision_question_attempt'] = {
                    'question': manager.decision_question,
                    'executed': list(manager.decision_attempts.values()),
                }
            rejection = decision_learning.latest_rejection(manager.session, manager.frontier)
            if rejection:
                initial['decision_question_rejection'] = rejection
    if pending_catalog_page is not None:
        from ..interval_catalog import fit_initial_page

        user_packet = {key: value for key, value in initial.items() if key != 'operator_clarifications'}
        page = fit_initial_page(pending_catalog_page, user_packet, limit_bytes=24576)
        if page is not None:
            initial['interval_catalog_page'] = page
    return initial
