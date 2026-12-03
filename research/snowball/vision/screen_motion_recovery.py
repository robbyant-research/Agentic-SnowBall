"""Rebuild fixed-camera motion examples from sealed public receipts and images."""

from pathlib import Path

from ..experience.closed_archive import recover_archives
from ..memory import encoded
from .screen_history import collect


def _initialize(store):
    store.db.execute("""CREATE TABLE IF NOT EXISTS recovered_screen_motion(
        run TEXT NOT NULL, camera TEXT NOT NULL, chain TEXT NOT NULL,
        chain_sha256 TEXT NOT NULL, source_index_sha256 TEXT NOT NULL,
        source_snapshot_sha256 TEXT NOT NULL, samples TEXT NOT NULL,
        PRIMARY KEY(run,camera)
    )""")


def _sources(episode):
    """Restrict reconstruction to exact body observations and receipts in the chain."""
    recorded = {ref['id']: ref for ref in episode.payload['sources']
                if ref['kind'] in ('observation', 'receipt')}
    public = []
    for ref in episode.payload['public_trace_refs']:
        if (ref['visibility'] != 'policy' or ref['kind'] not in ('observation', 'receipt')
                or Path(ref['path']).parent != episode.run / 'events'
                or ref['sequence'] >= episode.sequence):
            continue
        expected = recorded.get(ref['id'])
        if expected is None:
            continue
        if any(ref[field] != expected[field] for field in ('kind', 'sha256', 'sequence')):
            raise ValueError(f'Public motion evidence differs from the sealed chain: {ref["id"]}')
        public.append(ref)
    return public


def _recover(store, episode, camera):
    samples = collect(episode.run, _sources(episode), camera)
    episode.check_ledger()
    store.db.execute(
        'INSERT INTO recovered_screen_motion VALUES(?,?,?,?,?,?,?)',
        (episode.run.name, camera, episode.chain, episode.chain_sha256, episode.ledger_sha256,
         episode.snapshot_sha256, encoded(samples)),
    )
    return {**episode.provenance(), 'camera': camera, 'status': 'recovered', 'samples': len(samples)}


def recover_snapshot(input_path, output_path, *, runs_dir, source_runs, camera):
    """Start an RGB memory using only derived motion and its source identities."""
    if not isinstance(camera, str) or not 1 <= len(camera) <= 80 or camera != camera.strip():
        raise ValueError('Choose the name of a fixed camera')
    return recover_archives(
        input_path, output_path, runs_dir=runs_dir, source_runs=source_runs, initialize=_initialize,
        recover=lambda store, episode: _recover(store, episode, camera), copy_input=False,
    )
