"""Validate and order publication references within an atomic group."""
from __future__ import annotations


def _local_publication_graph(group, *, path='group'):
    """Validate all local edges before writes; stable-sort only permitted dependencies."""
    import heapq, re

    definitions = {}
    issues = []
    ops = group.get('knowledge_ops', [])

    def issue(at, kind, **data):
        issues.append({'path': at, 'kind': kind, **data})

    for field, kind, prefix in (('memory_patch', 'case', 'c'), ('knowledge_ops', 'knowledge', 'k')):
        for i, op in enumerate(group.get(field, [])):
            local = op.get('local')
            at = f'{path}.{field}[{i}].local'
            if local is None:
                continue
            if not isinstance(local, str) or not re.fullmatch(prefix + r'[1-9][0-9]*', local):
                issue(at, 'invalid_local', expected=prefix + '1,' + prefix + '2')
                continue
            if kind == 'knowledge' and op.get('op') != 'add':
                issue(at, 'invalid_local_operation', local=local, required='add')
                continue
            definitions.setdefault(local, []).append((kind, i, at))
    for local, places in definitions.items():
        if len(places) > 1:
            for _, _, at in places:
                issue(at, 'duplicate', local=local, definitions=[p[2] for p in places])
    for i, item in enumerate(group.get('dispositions', [])):
        local = item.get('case')
        if (
            isinstance(local, str)
            and re.fullmatch(r'c[1-9][0-9]*', local)
            and local not in definitions
        ):
            issue(
                f'{path}.dispositions[{i}].case',
                'missing',
                local=local,
                required='Define the case in this same atomic group.',
            )
    deps = [set() for _ in ops]
    relations = {}
    for i, op in enumerate(ops):
        for j, ref in enumerate(op.get('refs', [])):
            at = f'{path}.knowledge_ops[{i}].refs[{j}]'
            typ = ref.get('type')
            local = ref.get('local')
            if typ == 'knowledge' and ref.get('relation') != 'related':
                issue(
                    at + '.relation',
                    'invalid_relation',
                    required='related',
                    qualification='Knowledge links require relation=related; navigation is never physical support.',
                )
            if 'local' not in ref:
                continue
            if 'id' in ref or typ not in ('case', 'knowledge') or not isinstance(local, str):
                issue(
                    at,
                    'ambiguous',
                    local=local,
                    required='Exactly one local of the declared type, without id.',
                )
                continue
            places = definitions.get(local, [])
            if not places:
                issue(
                    at,
                    'missing',
                    local=local,
                    required='Define the source in this same atomic group.',
                )
                continue
            if len(places) != 1:
                issue(at, 'ambiguous', local=local)
                continue
            kind, source, _ = places[0]
            if kind != typ:
                issue(at, 'type_mismatch', local=local, declared_type=kind, requested_type=typ)
                continue
            if typ == 'knowledge':
                deps[i].add(source)
                relations[i, source] = ref.get('relation')
    # Preserve all existing-target update ordering and exact versions of raw-ID
    # knowledge references. Sorting must never silently rebind an old K version.
    writers = {}
    previous = None
    for i, op in enumerate(ops):
        if op.get('op') != 'add':
            if previous is not None:
                deps[i].add(previous)
                relations.setdefault((i, previous), 'existing_update_order')
            previous = i
        identifier = op.get('id')
        if identifier is not None and not isinstance(identifier, str):
            issue(f'{path}.knowledge_ops[{i}].id', 'invalid_id')
        elif identifier:
            writers.setdefault(identifier, []).append(i)
    for i, op in enumerate(ops):
        for ref in op.get('refs', []):
            if ref.get('type') != 'knowledge' or not ref.get('id'):
                continue
            if not isinstance(ref['id'], str):
                issue(f'{path}.knowledge_ops[{i}].refs', 'invalid_id')
                continue
            for w in writers.get(ref['id'], []):
                if w == i:
                    continue
                after, before = (i, w) if w < i else (w, i)
                deps[after].add(before)
                relations.setdefault((after, before), 'existing_version_order')
    # One complete cycle witness per strongly connected component. This reports
    # every cyclic component without enumerating exponentially many cycle paths.
    visited = set()
    finish = []
    for root in range(len(ops)):
        if root in visited:
            continue
        visited.add(root)
        frames = [(root, iter(sorted(deps[root])))]
        while frames:
            v, edges = frames[-1]
            try:
                w = next(edges)
            except StopIteration:
                finish.append(v)
                frames.pop()
                continue
            if w not in visited:
                visited.add(w)
                frames.append((w, iter(sorted(deps[w]))))
    reverse = [set() for _ in ops]
    for i, parents in enumerate(deps):
        for parent in parents:
            reverse[parent].add(i)
    assigned = set()
    components = []
    for root in reversed(finish):
        if root in assigned:
            continue
        component = set()
        todo = [root]
        assigned.add(root)
        while todo:
            v = todo.pop()
            component.add(v)
            for w in reverse[v] - assigned:
                assigned.add(w)
                todo.append(w)
        components.append(component)

    def label(i):
        return ops[i].get('local') or f'knowledge_ops[{i}]'

    for component in components:
        if len(component) == 1 and next(iter(component)) not in deps[next(iter(component))]:
            continue
        route = []
        positions = {}
        v = min(component)
        while v not in positions:
            positions[v] = len(route)
            route.append(v)
            v = min(deps[v] & component)
        cycle = route[positions[v] :] + [v]
        issue(
            f'{path}.knowledge_ops',
            'cycle',
            cycle=[label(i) for i in cycle],
            edges=[
                {'from': label(a), 'to': label(b), 'relation': relations[a, b]}
                for a, b in zip(cycle, cycle[1:])
            ],
            members=[label(i) for i in sorted(component)],
            repair='Same-group knowledge references must be acyclic, including related navigation. Keep one related direction; existing version order cannot be reversed.',
        )
    if issues:
        return None, issues
    remaining = [len(d) for d in deps]
    children = [[] for _ in ops]
    for i, parents in enumerate(deps):
        for p in parents:
            children[p].append(i)
    ready = [i for i, n in enumerate(remaining) if not n]
    heapq.heapify(ready)
    order = []
    while ready:
        v = heapq.heappop(ready)
        order.append(v)
        for w in children[v]:
            remaining[w] -= 1
            if not remaining[w]:
                heapq.heappush(ready, w)
    assert len(order) == len(ops)
    return {**group, 'knowledge_ops': [ops[i] for i in order]}, []
