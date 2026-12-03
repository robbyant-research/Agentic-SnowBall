"""Demonstrate a trace and a verified memory handoff with synthetic evidence."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from ..memory import MemoryStore
from ..snapshots import sha256_file
from ..trace import RunTrace


def snapshot_handoff():
    with TemporaryDirectory(prefix='snowball-snapshot-') as temporary:
        root = Path(temporary)
        trace = RunTrace(root / 'example', {'source': 'synthetic example'})
        before = {'measured_wrist_mm': [0, 0, 0]}
        first = trace.event('observation', before)
        execution = {'before_observation': first['id'], 'executed_actions': 1}
        receipt = trace.event('receipt', execution)
        after = {'after_receipt': receipt['id'], 'measured_wrist_mm': [5, 0, 0]}
        last = trace.event('observation', after)
        snapshot = root / 'final_memory.sqlite'
        evidence = ((first, before), (receipt, execution), (last, after))

        with closing(MemoryStore(root / 'working.sqlite')) as store:
            for ref, payload in evidence:
                store.register(ref, payload)
            store.freeze(snapshot)

        next_store, manifest = MemoryStore.fork_snapshot(snapshot, root / 'next.sqlite')
        with closing(next_store):
            if any(next_store.evidence_payload(ref['id']) != payload for ref, payload in evidence):
                raise RuntimeError('The next episode did not inherit the ordered public evidence')
        if manifest['sha256'] != sha256_file(snapshot):
            raise RuntimeError('The sealed snapshot digest changed during handoff')
        return {
            'source': 'synthetic',
            'snapshot_sha256': manifest['sha256'],
            'before_observation': first['id'],
            'receipt': receipt['id'],
            'inherited_observation': last['id'],
            'executed_actions': execution['executed_actions'],
        }
