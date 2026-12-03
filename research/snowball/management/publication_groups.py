"""Apply independent publication groups and retain prior commits across continuations."""

from __future__ import annotations

import hashlib
import json
import sqlite3

from ..terminal_prompts import TERMINAL_CONTINUATION_INSTRUCTIONS
from .publication import SelectionRejected
from .publication_graph import _local_publication_graph


def publish_groups(manager, args):
    """Each explicit group is atomic; unrelated accepted groups survive a rejection."""
    permitted = {
        'expected_version',
        'answer',
        'groups',
        'default_knowledge',
        'history_refs',
        'complete',
    }
    if set(args) - permitted:
        raise ValueError('Use explicit groups; flat publication operations are not supported')
    complete = args.get('complete', True)
    if type(complete) is not bool:
        raise ValueError('complete must be boolean')
    if not complete:
        if manager.purpose != 'learn' or not manager.session.episode_ended:
            raise ValueError('Partial publication is only available in ended-episode learn')
        if manager.client.budget is not None and manager.client.budget.view()['remaining'] == 0:
            raise ValueError(
                'The final manager call must complete publication; partial publication cannot finish the request'
            )
    if args.get('expected_version') != manager.version:
        raise ValueError('Stale material version')
    groups = args.get('groups', [])
    if not isinstance(groups, list) or len(groups) > 8:
        raise ValueError('Use at most eight independent groups')
    original_targets = dict(manager.targets)
    committed = []
    issues = []
    organized = {}
    memory = []
    knowledge = []
    learning_issues = []
    if not hasattr(manager, 'group_commits'):
        manager.group_commits = {}
        manager.own_cases = {}
        manager.own_knowledge = {}
        manager.request_updates = []
        manager.request_memory = []
        manager.request_handles = {}
    if not hasattr(manager, 'request_decision_learning'):
        manager.request_decision_learning = []
    owners = {}
    blocked = {}
    for index, group in enumerate(groups):
        if not isinstance(group, dict) or any(
            not isinstance(v, list) or any(not isinstance(op, dict) for op in v)
            for v in group.values()
        ):
            blocked[index] = {'code': 'invalid_group_shape'}
            continue
        if any(
            not isinstance(op.get('refs', []), list)
            or any(not isinstance(r, dict) for r in op.get('refs', []))
            for op in group.get('knowledge_ops', [])
        ):
            blocked[index] = {
                'code': 'invalid_knowledge_refs',
                'path_detail': 'knowledge_ops.refs must be an array of source objects',
            }
            continue
        identifier_issues = []
        for field, keys in (
            ('memory_patch', ('claim_id', 'local')),
            ('knowledge_ops', ('id', 'local')),
            ('dispositions', ('case',)),
            ('processed', ('receipt_id',)),
        ):
            for op_index, op in enumerate(group.get(field, [])):
                for key in keys:
                    if key in op and not isinstance(op[key], str):
                        identifier_issues.append(
                            {
                                'path': f'groups[{index}].{field}[{op_index}].{key}',
                                'kind': 'invalid_identifier_type',
                                'required': 'string',
                            }
                        )
        for op_index, op in enumerate(group.get('knowledge_ops', [])):
            for ref_index, ref in enumerate(op.get('refs', [])):
                for key in ('type', 'id', 'local', 'relation'):
                    if key in ref and not isinstance(ref[key], str):
                        identifier_issues.append(
                            {
                                'path': f'groups[{index}].knowledge_ops[{op_index}].refs[{ref_index}].{key}',
                                'kind': 'invalid_identifier_type',
                                'required': 'string',
                            }
                        )
        if identifier_issues:
            blocked[index] = {
                'code': 'invalid_identifier_type',
                'reference_errors': identifier_issues,
                'committed': False,
            }
            continue
        writes = set()
        for field, kind, identifier in (
            ('memory_patch', 'case', 'claim_id'),
            ('knowledge_ops', 'knowledge', 'id'),
        ):
            for op in group.get(field, []):
                if op.get(identifier):
                    writes.add((kind, op[identifier]))
                if op.get('local'):
                    writes.add(('local', op['local']))
        writes.update(('disposition', op.get('case')) for op in group.get('dispositions', []))
        writes.update(('interval', op.get('receipt_id')) for op in group.get('processed', []))
        for op in group.get('knowledge_ops', []):
            for ref in op.get('refs', []):
                if ref.get('type') == 'case' and ref.get('id') in manager.targets:
                    writes.add(('disposition', ref['id']))
        for resource in writes:
            if resource in owners:
                prior = owners[resource]
                issue = {
                    'code': 'cross_group_write_dependency',
                    'resource': list(resource),
                    'repair': 'Merge writes/dispositions for the same entity into one group',
                }
                blocked[index] = issue
                blocked[prior] = issue
            else:
                owners[resource] = index
    for index, group in enumerate(groups):
        if index in blocked:
            continue
        reads = set()
        for op in group.get('knowledge_ops', []):
            reads.update((r.get('type'), r.get('id')) for r in op.get('refs', []) if r.get('id'))
        reads.update(('case', d.get('case')) for d in group.get('dispositions', []))
        for resource in reads:
            owner = owners.get(resource)
            if owner is not None and owner != index:
                issue = {
                    'code': 'cross_group_write_read_dependency',
                    'resource': list(resource),
                    'repair': 'Merge the writer and dependent reader into one group',
                }
                blocked[index] = issue
                blocked[owner] = issue
    for index, group in enumerate(groups):
        path = f'groups[{index}]'
        if index in blocked:
            issues.append({'path': path, **blocked[index]})
            continue
        if not isinstance(group, dict) or set(group) - {
            'memory_patch',
            'knowledge_ops',
            'dispositions',
            'processed',
            'decision_learning',
        }:
            issues.append({'path': path, 'code': 'invalid_group_fields'})
            continue
        original_group = group
        ordered, reference_errors = _local_publication_graph(group, path=path)
        if reference_errors:
            cross = [
                e
                for e in reference_errors
                if e['kind'] == 'missing'
                and (
                    ('local', e.get('local')) in owners
                    and owners[('local', e['local'])] != index
                    or e.get('local') in manager.request_handles
                )
            ]
            code = (
                'cross_group_dependency'
                if len(cross) == len(reference_errors)
                else 'local_reference_errors'
            )
            issues.append(
                {
                    'path': path,
                    'code': code,
                    'reference_errors': reference_errors,
                    'committed': False,
                    **(
                        {
                            'handles': [e['local'] for e in cross],
                            'repair': 'Merge dependent case and knowledge into one group',
                        }
                        if cross
                        else {}
                    ),
                }
            )
            continue
        group = ordered
        digest = hashlib.sha256(json.dumps(original_group, sort_keys=True).encode()).hexdigest()
        prior = manager.session.store.db.execute(
            'SELECT result FROM publication_groups WHERE request_id=? AND digest=?',
            (manager.request_id, digest),
        ).fetchone()
        if prior:
            saved = json.loads(prior[0])
            manager.request_handles.update(saved['local_handles'])
            manager.own_cases.update(
                {r['claim_id']: r['revision'] for r in saved['memory_updates']}
            )
            manager.own_knowledge.update(
                {r['id']: r['revision'] for r in saved['knowledge_updates']}
            )
            manager.visible_revisions.update(manager.own_cases)
            manager.visible_knowledge.update(manager.own_knowledge)
            organized.update(saved['case_dispositions'])
            for field, items in (
                ('request_memory', saved['memory_updates']),
                ('request_updates', saved['knowledge_updates']),
            ):
                prior_items = getattr(manager, field)
                for item in items:
                    if item not in prior_items:
                        prior_items.append(item)
            for item in saved.get('decision_learning', ()):
                if item not in manager.request_decision_learning:
                    manager.request_decision_learning.append(item)
            if saved.get('decision_learning_issue'):
                learning_issues.append({'group': index, 'reason': saved['decision_learning_issue']})
            committed.append({'group': index, 'already_committed': True, 'result': saved})
            continue
        declared = {
            op.get('local')
            for field in ('memory_patch', 'knowledge_ops')
            for op in group.get(field, [])
            if op.get('local')
        }
        if declared & manager.request_handles.keys():
            issues.append(
                {
                    'path': path,
                    'code': 'committed_handle_changed',
                    'handles': sorted(declared & manager.request_handles.keys()),
                }
            )
            continue
        foreign = [
            r['local']
            for op in group.get('knowledge_ops', [])
            for r in op.get('refs', [])
            if r.get('local') and r['local'] not in declared
        ]
        if foreign:
            issues.append(
                {
                    'path': path + '.knowledge_ops.refs',
                    'code': 'cross_group_dependency',
                    'handles': foreign,
                    'repair': 'Merge dependent case and knowledge into one group',
                }
            )
            continue
        # Local handles live within one group. Shared dependencies must share that group.
        ids = {p.get('claim_id') for p in group.get('memory_patch', [])}
        ids.update(d.get('case') for d in group.get('dispositions', []))
        ids.update(
            r.get('id')
            for op in group.get('knowledge_ops', [])
            for r in op.get('refs', [])
            if r.get('type') == 'case'
        )
        manager.targets = {k: v for k, v in original_targets.items() if k in ids}
        manager.foreign_decision_knowledge = {
            resource[1]
            for resource, owner in owners.items()
            if owner != index and resource[0] in ('knowledge', 'local')
        }
        try:
            result, _ = manager._publish(
                {**group, 'expected_version': manager.version, 'answer': args.get('answer')},
                select_defaults=False,
                emit=False,
                group_digest=digest,
            )
        except (KeyError, TypeError, ValueError, sqlite3.IntegrityError) as error:
            issues.append(
                {'path': path, 'code': 'group_rejected', 'reason': str(error), 'committed': False}
            )
            continue
        finally:
            manager.foreign_decision_knowledge = set()
        manager.group_commits[digest] = result
        manager.request_handles.update(result['local_handles'])
        committed.append({'group': index, 'publication': result['publication']})
        if result.get('decision_learning_issue'):
            learning_issues.append({'group': index, 'reason': result['decision_learning_issue']})
        manager.own_cases.update({r['claim_id']: r['revision'] for r in result['memory_updates']})
        manager.own_knowledge.update({r['id']: r['revision'] for r in result['knowledge_updates']})
        manager.request_updates.extend(result['knowledge_updates'])
        manager.request_memory.extend(result['memory_updates'])
        manager.request_decision_learning.extend(result.get('decision_learning', ()))
        organized.update(result['case_dispositions'])
        memory.extend(result['memory_updates'])
        knowledge.extend(result['knowledge_updates'])
        manager.visible_revisions.update(
            {r['claim_id']: r['revision'] for r in result['memory_updates']}
        )
        manager.visible_knowledge.update(
            {r['id']: r['revision'] for r in result['knowledge_updates']}
        )
    manager.targets = original_targets
    missing = {k: v for k, v in original_targets.items() if k not in organized}
    if missing and complete:
        issues.append({'path': 'groups', 'code': 'undisposed_targets', 'cases': missing})
    if 'default_knowledge' in args or 'history_refs' in args or not groups:
        manager.targets = {}
        try:
            final, _ = manager._publish(
                {
                    'expected_version': manager.version,
                    'answer': args.get('answer'),
                    **(
                        {
                            'default_knowledge': [
                                manager.request_handles.get(i, (i, None))[0]
                                for i in args['default_knowledge']
                            ]
                        }
                        if 'default_knowledge' in args
                        else {}
                    ),
                    **({'history_refs': args['history_refs']} if 'history_refs' in args else {}),
                },
                select_defaults='default_knowledge' in args or 'history_refs' in args,
                emit=False,
            )
            committed.append({'group': 'default_and_answer', 'publication': final['publication']})
        except (KeyError, TypeError, ValueError, sqlite3.IntegrityError) as error:
            issue = {
                'path': 'default_knowledge',
                'code': 'selection_rejected',
                'retained_defaults': manager.default_ids,
                'retained_history_refs': manager.history_ids,
            }
            issue.update(
                {'details': error.details}
                if isinstance(error, SelectionRejected)
                else {'reason': str(error)}
            )
            issues.append(issue)
        finally:
            manager.targets = missing
    manager.targets = missing
    result = {
        'status': 'NEEDS_WORK' if issues else 'PASS',
        'complete': complete,
        'version': manager.version,
        'answer': args.get('answer'),
        'publication': manager.publication,
        'committed_groups': committed,
        'issues': issues,
        'memory_updates': list(manager.request_memory),
        'knowledge_updates': list(manager.request_updates),
        'case_dispositions': organized,
        'retry_instruction': 'Resubmit only rejected groups at the returned version; committed groups must not be repeated.',
    }
    if manager.ended_learn and not complete:
        result['continuation_note'] = TERMINAL_CONTINUATION_INSTRUCTIONS
    if manager.request_decision_learning:
        result['decision_learning'] = list(manager.request_decision_learning)
    if learning_issues:
        result['decision_learning_issues'] = learning_issues
    result['delivery_manifest'] = manager.material_delivery()
    publication = manager.session.trace.event(
        'manager_group_publication',
        {
            **result,
            'purpose': manager.purpose,
            'question': manager.question,
            'provided_sources': sorted(manager.allowed),
            'source_frontier': manager.frontier,
            'case_revision_at_request': manager.revision,
            'knowledge_revision_at_request': manager.knowledge_revision,
            'default_ids': manager.default_ids,
            'default_versions': manager.default_versions,
            'history_ids': manager.history_ids,
            'history_versions': manager.history_versions,
            'local_handles': manager.request_handles,
        },
    )
    manager.publication = publication['id']
    result['publication'] = publication['id']
    if manager.purpose == 'review' and args.get('answer'):
        from ..leads import add

        with manager.session.store.db:
            add(
                manager.session.store,
                publication,
                {
                    'question': manager.question,
                    'answer': args['answer'],
                    'review_publication': publication['id'],
                    'source_refs': sorted(manager.allowed),
                    'qualification': 'Manager interpretation; not physical confirmation',
                },
            )
    return result, complete and not issues
