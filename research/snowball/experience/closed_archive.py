"""Verify source episodes and publish a derived copy of a sealed memory snapshot."""

from contextlib import ExitStack, closing
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from ..memory import MemoryStore
from ..public_events import read_policy_event
from ..snapshots import _no_pending_journal, sha256_file


@dataclass(frozen=True)
class ClosedEpisode:
    run: Path
    chain: str
    chain_sha256: str
    sequence: int
    ledger_sha256: str
    snapshot_sha256: str
    payload: dict

    def provenance(self):
        return {
            'run': self.run.name,
            'chain': self.chain,
            'chain_sha256': self.chain_sha256,
            'source_ledger_sha256': self.ledger_sha256,
            'source_snapshot_sha256': self.snapshot_sha256,
        }

    def check_ledger(self):
        if sha256_file(self.run / 'events.jsonl') != self.ledger_sha256:
            raise ValueError(f'Original public ledger changed during recovery for {self.run.name}')


def _episode_chain(database, run):
    row = database.execute(
        """SELECT chain.id,chain.path,chain.sha256,chain.payload,chain.sequence
           FROM episode_records AS episode JOIN evidence AS chain ON chain.id=episode.chain_ref
           WHERE episode.run=? AND chain.run=episode.run AND chain.kind='episode_chain'""",
        (run,),
    ).fetchone()
    if row is None:
        raise ValueError(f'Sealed episode chain is missing for {run}')
    return tuple(row)


def _verified_episode(database, run, input_path, input_sha256):
    name = run.name
    chain = _episode_chain(database, name)
    chain_id, chain_path, chain_sha, chain_payload, sequence = chain
    recording = json.loads((run / 'report.json').read_bytes())
    if recording.get('status') != 'PASS' or recording.get('sources_unchanged') is not True:
        raise ValueError(f'Original recording has not closed normally for {name}')

    sealed = run / 'final_memory.sqlite'
    end = json.loads(sealed.with_suffix('.manifest.json').read_bytes())
    physical = sealed.resolve()
    _no_pending_journal(sealed)
    _no_pending_journal(physical)
    digest = input_sha256 if physical == input_path.resolve() else sha256_file(sealed)
    if (end.get('scope') != 'complete_database_including_evidence_interpretations'
            or end.get('sha256') != digest):
        raise ValueError(f'Original recording has a different final snapshot for {name}')
    _no_pending_journal(sealed)
    _no_pending_journal(physical)
    with closing(sqlite3.connect(sealed.as_uri() + '?mode=ro&immutable=1', uri=True)) as database:
        if _episode_chain(database, name) != chain:
            raise ValueError(f'Input archive carries a different original chain for {name}')

    ledger = run / 'events.jsonl'
    ledger_sha = sha256_file(ledger)
    with ledger.open(encoding='utf-8') as stream:
        (reference,) = [ref for line in stream if (ref := json.loads(line))['id'] == chain_id]
    if (reference['sha256'], reference['path'], reference['sequence']) != (chain_sha, chain_path, sequence):
        raise ValueError(f'Archived chain and original ledger disagree for {name}')
    original = read_policy_event(run, reference)
    payload = json.loads(chain_payload)
    if original['kind'] != 'episode_chain' or original['payload'] != payload:
        raise ValueError(f'Wrong archive chain for {name}')
    return ClosedEpisode(run, chain_id, chain_sha, sequence, ledger_sha, digest, payload)


def recover_archives(input_path, output_path, *, runs_dir, source_runs, initialize, recover, copy_input=True):
    """Run a projection against verified original episodes in one new snapshot."""
    input_path = Path(input_path).absolute()
    output_path = Path(output_path).absolute()
    output_manifest = output_path.with_suffix('.manifest.json')
    runs_dir = Path(runs_dir).resolve()
    if any(path.exists() or path.is_symlink() for path in (output_path, output_manifest)):
        raise ValueError('Recovery needs a new snapshot and manifest path')
    if (not source_runs or any(not isinstance(name, str) or not name or name in ('.', '..')
            or Path(name).name != name for name in source_runs)
            or len(source_runs) != len(set(source_runs))):
        raise ValueError('Supply distinct original run names under the public runs directory')
    runs = [(runs_dir / name).resolve() for name in source_runs]
    if any(run.parent != runs_dir or run.name != name for run, name in zip(runs, source_runs, strict=True)):
        raise ValueError('An original run is outside the public runs directory')

    _no_pending_journal(input_path)
    _no_pending_journal(input_path.resolve())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='snowball-recover-', dir=output_path.parent) as temporary:
        working = Path(temporary) / 'working.sqlite'
        with ExitStack() as resources:
            if copy_input:
                store, manifest = MemoryStore.fork_snapshot(input_path, working)
                resources.enter_context(closing(store))
                database = store.db
            else:
                manifest = json.loads(input_path.with_suffix('.manifest.json').read_text())
                if sha256_file(input_path) != manifest['sha256']:
                    raise ValueError('Frozen database hash mismatch')
                database = resources.enter_context(closing(sqlite3.connect(
                    input_path.as_uri() + '?mode=ro&immutable=1', uri=True,
                )))
                revision = database.execute('SELECT COALESCE(MAX(revision),0) FROM claims').fetchone()[0]
                if revision != manifest['revision']:
                    raise ValueError('Frozen database revision mismatch')
                store = resources.enter_context(closing(MemoryStore(working)))
            _no_pending_journal(input_path)
            _no_pending_journal(input_path.resolve())
            if manifest.get('scope') != 'complete_database_including_evidence_interpretations':
                raise ValueError('Input needs a complete sealed memory snapshot')
            with store.db:
                initialize(store)
                report = [
                    recover(store, _verified_episode(database, run, input_path, manifest['sha256']))
                    for run in runs
                ]
            if not copy_input:
                _no_pending_journal(input_path)
                _no_pending_journal(input_path.resolve())
                if sha256_file(input_path) != manifest['sha256']:
                    raise ValueError('Source snapshot changed during recovery')
            if store.db.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                raise ValueError('Recovered snapshot failed its integrity check')
            staged = Path(temporary) / 'recovered.sqlite'
            block = store.freeze(staged)
        os.link(staged, output_path)
        try:
            os.link(staged.with_suffix('.manifest.json'), output_manifest)
        except OSError:
            if output_path.samefile(staged):
                output_path.unlink()
            raise
    return {'input_memory_sha256': manifest['sha256'], 'output_memory_sha256': block['sha256'],
            'sources': report, 'new_model_calls': 0, 'new_controls': 0}
