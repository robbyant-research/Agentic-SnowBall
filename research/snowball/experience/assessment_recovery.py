"""Recover a model-authored completion statement from a sealed public stop."""

import json
from types import SimpleNamespace

from ..memory import encoded
from ..public_events import read_policy_event
from .assessment import from_completed_receipt


def initialize(store):
    store.db.execute('''CREATE TABLE IF NOT EXISTS recovered_actor_assessments(
        chain TEXT PRIMARY KEY REFERENCES evidence(id), chain_sha256 TEXT NOT NULL,
        source_index_sha256 TEXT NOT NULL, source_snapshot_sha256 TEXT NOT NULL,
        payload TEXT NOT NULL
    )''')


def read_recovered(store, chain):
    """Use a recovered record only with its registered original episode chain."""
    if store.db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='recovered_actor_assessments'"
    ).fetchone() is None:
        return None
    row = store.db.execute(
        """SELECT recovered.payload FROM recovered_actor_assessments AS recovered
           JOIN evidence ON evidence.id=recovered.chain AND evidence.sha256=recovered.chain_sha256
           WHERE recovered.chain=? AND evidence.kind='episode_chain'""",
        (chain,),
    ).fetchone()
    return json.loads(row['payload']) if row else None


def _stop_sources(store, run, chain, through):
    if not chain['receipts']:
        return []
    stop = chain['receipts'][-1]
    after = chain['final_observation']
    if after is None or after != stop['post'] or stop['before'] is None:
        return []
    sources = {entry['id']: entry for entry in chain['sources']}
    references = {ref['id']: ref for ref in chain['public_trace_refs']}
    result = []
    for identifier, kind in ((stop['before'], 'observation'), (stop['id'], 'receipt'), (after, 'observation')):
        expected = sources.get(identifier)
        reference = references.get(identifier)
        if not expected or not reference or reference['visibility'] != 'policy':
            return []
        row = store.db.execute(
            'SELECT id,kind,sequence,sha256,payload FROM evidence WHERE id=? AND run=? AND sequence<?',
            (identifier, run.name, through),
        ).fetchone()
        if (not row or row['kind'] != kind
                or any(row[key] != expected[key] or row[key] != reference[key]
                       for key in ('id', 'kind', 'sequence', 'sha256'))):
            raise ValueError(f'Recovered stop evidence differs from the original chain: {identifier}')
        event = read_policy_event(run, reference)
        if event['payload'] != json.loads(row['payload']):
            raise ValueError(f'Stop evidence payload differs from the sealed copy: {identifier}')
        result.append(dict(row))
    return result


def recover(store, run, chain, identity, *, sequence):
    if chain['summary'].get('public_model_assessment') is not None:
        return 'already_in_episode_chain'
    if chain['summary'].get('termination') != 'primary_completion_claim':
        return 'no_model_completion_declaration'

    chain_id = identity['chain']
    provenance = (identity['chain_sha256'], identity['source_ledger_sha256'], identity['source_snapshot_sha256'])
    prior = store.db.execute(
        """SELECT chain_sha256,source_index_sha256,source_snapshot_sha256
           FROM recovered_actor_assessments WHERE chain=?""",
        (chain_id,),
    ).fetchone()
    if prior is not None:
        if tuple(prior) != provenance:
            raise ValueError(f'Assessment recovery source changed for {run.name}')
        return 'already_recovered'

    sources = _stop_sources(store, run, chain, sequence)
    if not sources:
        return 'unverified_completion_declaration'
    _, stop, after = sources
    session = SimpleNamespace(
        trace=SimpleNamespace(root=run),
        last_receipt={'id': stop['id'], 'data': json.loads(stop['payload'])},
        current_observation={'id': after['id'], 'data': json.loads(after['payload'])},
    )
    assessment = from_completed_receipt(session, sources)
    if assessment is None:
        return 'unverified_completion_declaration'
    store.db.execute(
        'INSERT INTO recovered_actor_assessments VALUES(?,?,?,?,?)',
        (chain_id, *provenance, encoded(assessment)),
    )
    return 'recovered'
