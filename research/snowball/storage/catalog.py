"""Archive case routes and list the knowledge available within them."""

import json
from collections import Counter

from .encoding import encoded
from .visibility import _VisibilityRead, _visibility_snapshot


FAMILIES = {
    'body': ('frame_map', 'geometry', 'tool_mount', 'visual_action'),
    'external': ('scene_geometry', 'contact_response', 'retention_release'),
}


def initialize(store):
    if getattr(store, '_library_initialized', False):
        return
    store.db.executescript(
        '''
      CREATE TABLE IF NOT EXISTS case_navigation(
        revision INTEGER PRIMARY KEY REFERENCES claims(revision),domain TEXT NOT NULL,
        family TEXT NOT NULL,roles TEXT NOT NULL);
      CREATE INDEX IF NOT EXISTS case_route ON case_navigation(domain,family,revision);
      CREATE TABLE IF NOT EXISTS reusable_knowledge(
        revision INTEGER PRIMARY KEY AUTOINCREMENT,id TEXT NOT NULL,domain TEXT NOT NULL,
        family TEXT NOT NULL,question TEXT NOT NULL,text TEXT NOT NULL,conditions TEXT NOT NULL,params TEXT NOT NULL,dependencies TEXT NOT NULL,
        strength TEXT NOT NULL,use_hint TEXT NOT NULL,unknowns TEXT NOT NULL,refs TEXT NOT NULL,
        status TEXT NOT NULL,UNIQUE(id,revision));
      CREATE INDEX IF NOT EXISTS knowledge_route ON reusable_knowledge(domain,family,id,revision);
      CREATE TABLE IF NOT EXISTS case_disposition(
        sequence INTEGER PRIMARY KEY AUTOINCREMENT,request_id TEXT NOT NULL,
        case_id TEXT NOT NULL,case_revision INTEGER NOT NULL REFERENCES claims(revision),
        action TEXT NOT NULL,knowledge_revisions TEXT NOT NULL,reason TEXT NOT NULL,
        UNIQUE(request_id,case_revision));
      CREATE TABLE IF NOT EXISTS publication_groups(
        request_id TEXT NOT NULL,digest TEXT NOT NULL,result TEXT NOT NULL,
        PRIMARY KEY(request_id,digest));
      CREATE TABLE IF NOT EXISTS processed_intervals(
        receipt_id TEXT PRIMARY KEY REFERENCES evidence(id),request_id TEXT NOT NULL,
        disposition TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS knowledge_contract_basis(
        revision INTEGER PRIMARY KEY REFERENCES reusable_knowledge(revision),basis TEXT NOT NULL);
    '''
    )
    store._library_initialized = True


def classify_archived_case(row):
    """One-time coarse data curation; physical qualifications/evidence never change."""
    text = row['module'].lower()
    subject = (row['text'] + ' ' + row['conditions']).lower()
    entity = row['entity']
    if row['role'] == 'interaction':
        domain = 'external'
        family = (
            'retention_release'
            if (
                any(
                    w in text
                    for w in (
                        'retent',
                        'handover',
                        'rotation',
                        'reorient',
                        'lift',
                        'transport',
                        'release',
                    )
                )
                or (
                    'key' in subject
                    and any(w in subject for w in ('held', 'suspend', 'grasp', 'fingers'))
                )
                or ('broom' in subject and any(w in subject for w in ('donor', 'receiv')))
                or ('dustpan' in subject and 'released' in subject)
            )
            else 'contact_response'
        )
    elif entity == 'scene_object' and row['role'] == 'scene_observation':
        domain = 'external'
        family = 'scene_geometry'
    else:
        domain = 'body'
        family = (
            'visual_action'
            if any(w in text for w in ('camera', 'wrist', 'visibility', 'occlusion'))
            else 'tool_mount'
            if row['role'] == 'binding_geometry'
            else 'frame_map'
            if 'translation' in text or 'home' in text
            else 'geometry'
        )
    return (
        domain,
        family,
        {'entity': entity or 'unknown', 'observable': row['observable'] or 'unknown'},
    )


def organize_archive(store):
    initialize(store)
    total = store.db.execute(
        'SELECT COUNT(*) FROM claims c JOIN claim_reading r ON r.revision=c.revision'
    ).fetchone()[0]
    rows = store.db.execute(
        'SELECT c.*,r.role,g.entity,g.observable FROM claims c '
        'JOIN claim_reading r ON r.revision=c.revision LEFT JOIN claim_grounding g ON g.revision=c.revision '
        'LEFT JOIN case_navigation n ON n.revision=c.revision WHERE n.revision IS NULL'
    ).fetchall()
    with store.db:
        for row in rows:
            domain, family, roles = classify_archived_case(row)
            store.db.execute(
                'INSERT OR IGNORE INTO case_navigation VALUES(?,?,?,?)',
                (row['revision'], domain, family, encoded(roles)),
            )
    return {'indexed_case_revisions': total, 'physical_claims_changed': False}


def route(domain=None, family=None):
    if domain is not None and domain not in FAMILIES:
        raise ValueError('Unknown memory domain')
    if family is not None and family not in (
        FAMILIES[domain] if domain else sum(FAMILIES.values(), ())
    ):
        raise ValueError('Unknown memory family')


def navigation(store, *, domain=None, family=None, at=None, frontier=None, requested_roles=None):
    initialize(store)
    route(domain, family)
    with _visibility_snapshot(store):
        at = store.revision if at is None else at
        seen = set()
        visible = []
        candidates = store.db.execute(
            'SELECT c.id,n.* FROM claims c JOIN case_navigation n ON n.revision=c.revision '
            'WHERE c.revision<=? ORDER BY c.revision DESC',
            (at,),
        ).fetchall()
        read = (
            _VisibilityRead(store, at, frontier, None)
            if frontier is not None and len(candidates) >= 128
            else None
        )
        for row in candidates:
            if row['id'] in seen:
                continue
            if read is not None:
                if not read.case_visible(row['revision']):
                    continue
            elif frontier is not None:
                sources = store.provenance_at(row['revision'])['evidence']
                if any(
                    (
                        ref := store.db.execute(
                            'SELECT run,sequence FROM evidence WHERE id=?', (source,)
                        ).fetchone()
                    )
                    is None
                    or ref['sequence'] > frontier.get(ref['run'], -1)
                    for source in sources
                ):
                    continue
            seen.add(row['id'])
            visible.append(row)
        counts = Counter((row['domain'], row['family']) for row in visible)
        result = {
            'families': FAMILIES,
            'case_counts': [
                {'domain': d, 'family': f, 'cases': n} for (d, f), n in sorted(counts.items())
            ],
            'layers': ['knowledge', 'case', 'evidence'],
        }
        # Role values are an explicit family-level entry, never an unbounded startup catalog.
        if family is not None:
            facets = {}
            for row in visible:
                if row['family'] != family or (domain is not None and row['domain'] != domain):
                    continue
                for key, value in json.loads(row['roles']).items():
                    facets.setdefault(key, Counter())[value] += 1
            result['scope'] = {'domain': domain, 'family': family, 'case_revision': at}
            result['role_facets'] = {}
            for key, values in sorted(facets.items()):
                ordered = sorted(
                    values.items(),
                    key=lambda v: (v[0] != (requested_roles or {}).get(key), -v[1], v[0]),
                )
                result['role_facets'][key] = {
                    'values': [{'value': v, 'cases': n} for v, n in ordered[:8]],
                    'other_values': max(0, len(ordered) - 8),
                }
        return result
