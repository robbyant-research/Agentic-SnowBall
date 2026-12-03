"""Read consistent versions with source and lineage checks."""

from __future__ import annotations

import json
from contextlib import contextmanager


def source_visible(store, source, frontier):
    row = store.db.execute('SELECT run,sequence FROM evidence WHERE id=?', (source,)).fetchone()
    return row is not None and (frontier is None or row['sequence'] <= frontier.get(row['run'], -1))


class _VisibilityRead:
    """Bulk raw authorities, lazy exact evidence folds, one synchronous read only."""

    def __init__(self, store, case_at, frontier, snapshot, knowledge_at=None):
        self.case_at = case_at
        self.frontier = None if frontier is None else dict(frontier)
        self.own = dict((snapshot or {}).get('cases', {}))
        self.cases = {}
        self.links = {}
        self.journal = {}
        self.case_cache = {}
        self.source_cache = {}
        limit = max([case_at, *self.own.values()])
        for row in store.db.execute('SELECT revision,id FROM claims WHERE revision<=?', (limit,)):
            self.cases[row['revision']] = row['id']
        for row in store.db.execute(
            'SELECT revision,evidence_id FROM claim_evidence WHERE revision<=?', (limit,)
        ):
            self.links.setdefault(row['revision'], []).append(row['evidence_id'])
        for row in store.db.execute(
            'SELECT c.id,c.revision,d.patch,c.conditions,c.dependencies FROM claims c '
            'JOIN decisions d ON d.revision=c.revision AND d.accepted=1 WHERE c.revision<=? '
            'ORDER BY c.revision,d.n',
            (limit,),
        ):
            self.journal.setdefault(row['id'], []).append(
                (row['revision'], row['patch'], row['conditions'], row['dependencies'])
            )
        self.sources = {
            row['id']: (row['run'], row['sequence'])
            for row in store.db.execute('SELECT id,run,sequence FROM evidence')
        }
        self.knowledge_versions = {}
        self.knowledge_rows = {}
        if knowledge_at is not None:
            limit = max([knowledge_at, *(snapshot or {}).get('knowledge', {}).values()])
            for row in store.db.execute(
                'SELECT * FROM reusable_knowledge WHERE revision<=? ORDER BY revision DESC',
                (limit,),
            ):
                self.knowledge_versions[(row['id'], row['revision'])] = row
                self.knowledge_rows.setdefault(row['id'], []).append(row)

    def source_visible(self, source):
        if source not in self.source_cache:
            row = self.sources.get(source)
            self.source_cache[source] = row is not None and (
                self.frontier is None or row[1] <= self.frontier.get(row[0], -1)
            )
        return self.source_cache[source]

    def case_visible(self, revision):
        if revision in self.case_cache:
            return self.case_cache[revision]
        identifier = self.cases.get(revision)
        if identifier is None or not (
            revision <= self.case_at or self.own.get(identifier) == revision
        ):
            return False
        current = True
        negative = True
        for at, raw, conditions, dependencies in self.journal.get(identifier, []):
            if at > revision:
                break
            patch = json.loads(raw)
            op = patch.get('op', 'new')
            if op in ('new', 'revise'):
                current = True
            # AND over source unions is equivalent, including vacuous empty sets.
            current = all(self.source_visible(s) for s in self.links.get(at, ())) and current
            if op == 'counterexample':
                # Keep historical negative sources even after a subsequent revise.
                # Parse their qualifications as the authority projection did; malformed
                # referenced counterexample material must not become newly readable.
                json.loads(conditions)
                json.loads(dependencies)
                negative = (
                    all(self.source_visible(s) for s in patch.get('evidence', [])) and negative
                )
        self.case_cache[revision] = current and negative
        return self.case_cache[revision]


@contextmanager
def _visibility_snapshot(store):
    owned = not store.db.in_transaction
    if owned:
        store.db.execute('SAVEPOINT snowball_visible_read')
    try:
        yield
    finally:
        if owned:
            store.db.execute('RELEASE SAVEPOINT snowball_visible_read')


def case_visible(store, revision, case_at, frontier, snapshot=None):
    row = store.db.execute('SELECT id FROM claims WHERE revision=?', (revision,)).fetchone()
    own = (snapshot or {}).get('cases', {})
    return (
        row is not None
        and (revision <= case_at or own.get(row['id']) == revision)
        and all(
            source_visible(store, s, frontier) for s in store.provenance_at(revision)['evidence']
        )
    )


def latest_case(store, identifier, case_at, frontier, snapshot=None):
    own = (snapshot or {}).get('cases', {}).get(identifier, -1)
    return next(
        (
            r
            for r in store.db.execute(
                'SELECT * FROM claims WHERE id=? AND (revision<=? OR revision=?) ORDER BY revision DESC',
                (identifier, case_at, own),
            )
            if case_visible(store, r['revision'], case_at, frontier, snapshot)
        ),
        None,
    )


def knowledge_visible(
    store, row, case_at, knowledge_at, frontier, seen=None, snapshot=None, _memo=None, _read=None
):
    # Iterative DFS handles long navigation chains. Memo lives only in one
    # synchronous read scope; it never survives a frontier/snapshot/write change.
    blocked = set(seen or ())
    memo = {} if _memo is None or blocked else _memo
    root = (row['id'], row['revision'])
    if root in blocked:
        return False
    if root in memo:
        return memo[root]
    path = {root}
    stack = [(root, iter(json.loads(row['refs'])))]

    def rejected():
        for key in path:
            memo[key] = False
        return False

    while stack:
        key, refs = stack[-1]
        try:
            ref = next(refs)
        except StopIteration:
            memo[key] = True
            path.remove(key)
            stack.pop()
            continue
        if ref['type'] == 'case':
            visible = (
                _read.case_visible(ref['revision'])
                if _read is not None
                else case_visible(store, ref['revision'], case_at, frontier, snapshot)
            )
            if not visible:
                return rejected()
        elif ref['type'] == 'evidence':
            visible = (
                _read.source_visible(ref['id'])
                if _read is not None
                else source_visible(store, ref['id'], frontier)
            )
            if not visible:
                return rejected()
        else:
            child = (ref['id'], ref['revision'])
            if child in blocked or child in path:
                return rejected()
            if child in memo:
                if not memo[child]:
                    return rejected()
                continue
            own = (snapshot or {}).get('knowledge', {}).get(ref['id'], -1)
            source = (
                (
                    _read.knowledge_versions.get(child)
                    if _read is not None
                    and (ref['revision'] <= knowledge_at or ref['revision'] == own)
                    else None
                )
                if _read is not None
                else store.db.execute(
                    'SELECT * FROM reusable_knowledge WHERE id=? AND revision=? AND (revision<=? OR revision=?)',
                    (ref['id'], ref['revision'], knowledge_at, own),
                ).fetchone()
            )
            if source is None:
                return rejected()
            path.add(child)
            stack.append((child, iter(json.loads(source['refs']))))
    return True


def latest_knowledge(
    store, identifier, case_at, knowledge_at, frontier, snapshot=None, _memo=None, _read=None
):
    own = (snapshot or {}).get('knowledge', {}).get(identifier, -1)
    candidates = (
        [
            r
            for r in _read.knowledge_rows.get(identifier, [])
            if r['revision'] <= knowledge_at or r['revision'] == own
        ]
        if _read is not None
        else store.db.execute(
            'SELECT * FROM reusable_knowledge WHERE id=? AND (revision<=? OR revision=?) ORDER BY revision DESC',
            (identifier, knowledge_at, own),
        )
    )
    return next(
        (
            r
            for r in candidates
            if knowledge_visible(
                store,
                r,
                case_at,
                knowledge_at,
                frontier,
                snapshot=snapshot,
                _memo=_memo,
                _read=_read,
            )
        ),
        None,
    )


def lineage_roots(store, runs):
    from pathlib import Path

    roots = set()
    for run in runs:
        evidence = store.db.execute(
            'SELECT path FROM evidence WHERE run=? LIMIT 1', (run,)
        ).fetchone()
        path = Path(evidence['path']).parent.parent
        seen = set()
        while path.name not in seen:
            seen.add(path.name)
            manifest = path / 'manifest.json'
            if not manifest.exists():
                break
            provenance = json.loads(manifest.read_text())
            prefix = provenance.get('prefix_replay')
            restart = provenance.get('infrastructure_restart')
            if prefix:
                path = Path(prefix.get('source_run') or prefix.get('run'))
            elif restart:
                field = (
                    'prior_source_run'
                    if restart.get('additional_physical_attempt') is True
                    else 'source_run'
                )
                # The original Responses study recorded lineage in a separate recovery file.
                if ('previous_run' in restart and 'additional_physical_attempt' not in restart
                        and 'source_run' not in restart and 'prior_source_run' not in restart):
                    if restart.get('allowance_rule') not in (
                            'fresh_full_allowance', 'debit_interrupted_replacement_allowance'):
                        raise ValueError('Unrecognized recorded restart allowance rule')
                    record = json.loads(Path(restart['recovery_record']).read_text())
                    source = restart['previous_run']
                    if (record['prior_attempt'] != source
                            or record['global_episode'] != restart['previous_global_episode']
                            or record['prior_steps'] != restart['prior_step_count']
                            or record.get('action_replay') is not False
                            or record.get('responses_replay') is not False):
                        raise ValueError('Recorded restart lineage contradicts recovery record')
                    if 'layout' in restart and record['layout'] != restart['layout']:
                        raise ValueError('Recorded restart layout contradicts recovery record')
                    field = 'previous_run'
                else:
                    source = restart[field]
                if not isinstance(source, str) or not source.strip():
                    raise ValueError('Restart lineage requires a nonempty ' + field)
                path = Path(source)
            else:
                break
        roots.add(path.name)
    return roots
