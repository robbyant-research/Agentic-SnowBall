"""Open a fresh library from the registered public reset and task records."""

from hashlib import sha256
import json


EMPTY_PREPARATION = 'empty_library_preparation'


def prepare_empty_library(session):
    """Leave conventional preparation in charge whenever prior material exists."""
    manager = session.manager
    observation = session.current_observation
    body = session.body_prior
    task = session.task_specification
    if (
        not (observation and body and task)
        or manager.prepared
        or manager.version
        or manager.publication is not None
        or session.last_receipt is not None
        or session.stop_requested()
    ):
        return False
    budgets = (session.budget, manager.client.budget)
    if any(budget is None or budget.view()['used'] for budget in budgets):
        return False
    start_reference = body['data'].get('episode_start_reference') or {}
    if start_reference.get('source_observation') != observation['id']:
        return False

    references = {
        'observation': observation['id'],
        'known_config': body['id'],
        'task_specification': task['id'],
    }
    db = session.store.db
    registered = {
        (row['kind'], row['id'], row['run'])
        for row in db.execute('SELECT kind, id, run FROM evidence LIMIT 4')
    }
    if registered != {(kind, ref, session.episode) for kind, ref in references.items()}:
        return False
    if db.execute(
        'SELECT 1 FROM claims UNION ALL SELECT 1 FROM reusable_knowledge '
        'UNION ALL SELECT 1 FROM publication_groups LIMIT 1'
    ).fetchone():
        return False

    prefix = manager.prefix_view()
    session.trace.event(EMPTY_PREPARATION, {
        'sources': references,
        'material_scope': manager.material_scope(),
        'preparation_sha256': sha256(json.dumps(prefix, ensure_ascii=False).encode()).hexdigest(),
        'manager_native_invocations': 0,
    })
    manager.prepared = True
    return True


def restore_empty_preparation(session, checkpoint):
    """Restore the preparation boundary without constructing a model publication."""
    payload = checkpoint['payload']
    start_reference = session.body_prior['data'].get('episode_start_reference') or {}
    references = {
        'observation': start_reference.get('source_observation'),
        'known_config': session.body_prior['id'],
        'task_specification': session.task_specification['id'],
    }
    if (
        checkpoint['visibility'] != 'policy'
        or checkpoint['id'] != f"{session.episode}:e{checkpoint['sequence']:06d}"
        or payload.get('sources') != references
        or payload.get('manager_native_invocations') != 0
        or payload.get('material_scope', {}).get('version') != 0
    ):
        raise ValueError('Empty preparation checkpoint differs from the public start')
    for kind, ref in references.items():
        row = session.store.db.execute(
            'SELECT run, kind, sequence FROM evidence WHERE id=?', (ref,),
        ).fetchone()
        if (
            row is None
            or (row['run'], row['kind']) != (session.episode, kind)
            or row['sequence'] >= checkpoint['sequence']
        ):
            raise ValueError('Empty preparation source is unavailable at the recorded boundary')
    session.manager.prepared = True
