"""Recover original actor observations for legacy, normally closed episodes."""

import json
from pathlib import Path

from ..memory import encoded
from . import assessment_recovery
from .actor_history import index_archive
from .actor_observations import collect
from .closed_archive import recover_archives


def recovered_records(store, chain, chain_sha256):
    """Read the projection for this exact chain when it predates native archiving."""
    if store.db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='recovered_actor_observations'"
    ).fetchone() is None:
        return {}
    row = store.db.execute(
        "SELECT payload FROM recovered_actor_observations WHERE chain=? AND chain_sha256=?",
        (chain, chain_sha256),
    ).fetchone()
    return json.loads(row['payload']) if row is not None else {}


def _recover(store, episode, *, include_assessments):
    run = episode.run
    identity = run.name
    chain_id = episode.chain
    registered = episode.payload
    result = episode.provenance()
    if include_assessments:
        result['assessment_status'] = assessment_recovery.recover(
            store, run, registered, result, sequence=episode.sequence,
        )
        episode.check_ledger()
    if 'actor_observations' in registered:
        return {**result, 'status': 'already_in_episode_chain', 'receipts': len(registered['actor_observations'])}
    previous = store.db.execute(
        """SELECT chain_sha256,source_index_sha256,source_snapshot_sha256,payload
           FROM recovered_actor_observations WHERE chain=?""", (chain_id,),
    ).fetchone()
    if previous is not None:
        if tuple(previous)[:3] != (episode.chain_sha256, episode.ledger_sha256, episode.snapshot_sha256):
            raise ValueError(f'Recovery source changed for {identity}')
        records = json.loads(previous['payload'])
        state = 'already_recovered'
    else:
        boundary = max(
            (ref['sequence'] for ref in registered['public_trace_refs']
             if ref['visibility'] == 'policy' and ref['id'].startswith(f'{identity}:e')
             and Path(ref['path']).parent == run / 'events' and ref['sequence'] < episode.sequence),
            default=0,
        )
        if not boundary:
            raise ValueError(f'Original archive has no closed public observation frontier for {identity}')
        records = collect(run, through=boundary, continuations=True)
        episode.check_ledger()
        for receipt, record in records.items():
            evidence = [(receipt, 'receipt', record['receipt_sha256']),
                        (record['before'], 'observation', record['before_sha256'])]
            evidence.extend((note['observation'], 'observation', note['observation_sha256'])
                            for note in record['actor_words'])
            if 'action_observation' in record:
                evidence.append((record['action_observation'], 'observation', record['action_observation_sha256']))
            for key, kind, expected in evidence:
                row = store.db.execute(
                    'SELECT sha256 FROM evidence WHERE id=? AND run=? AND kind=? AND sequence<?',
                    (key, identity, kind, episode.sequence),
                ).fetchone()
                if row is None or row['sha256'] != expected:
                    raise ValueError(f'Recovered evidence differs from the carried archive for {identity}: {key}')
        if records:
            index_archive(store, identity, records)
        store.db.execute(
            'INSERT INTO recovered_actor_observations VALUES(?,?,?,?,?)',
            (chain_id, episode.chain_sha256, episode.ledger_sha256, episode.snapshot_sha256, encoded(records)),
        )
        state = 'recovered'
    return {**result, 'status': state, 'receipts': len(records),
            'original_statements': sum(len(row['actor_words']) for row in records.values())}


def recover_snapshot(input_path, output_path, *, runs_dir, source_runs, include_assessments=False):
    """Write a new snapshot containing derived notes and the original evidence."""
    def initialize(store):
        store.db.execute("""CREATE TABLE IF NOT EXISTS recovered_actor_observations(
            chain TEXT PRIMARY KEY REFERENCES evidence(id),chain_sha256 TEXT NOT NULL,
            source_index_sha256 TEXT NOT NULL,source_snapshot_sha256 TEXT NOT NULL,payload TEXT NOT NULL
        )""")
        if include_assessments:
            assessment_recovery.initialize(store)

    return recover_archives(
        input_path, output_path, runs_dir=runs_dir, source_runs=source_runs,
        initialize=initialize,
        recover=lambda store, episode: _recover(store, episode, include_assessments=include_assessments),
    )
