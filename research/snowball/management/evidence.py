"""Read evidence at the request frontier and track what the manager received."""
from __future__ import annotations

import hashlib
import json
from .. import library, readout
from ..action_digest import digest
from ..command_schedule import summarize_commands
from ..instances import source_physics_dt
from ..state import compact_body_state, evidence_state
from .receipt_requests import cached_plan_requests


def available(manager, source):
    row = manager.session.store.db.execute(
        'SELECT run,sequence FROM evidence WHERE id=?', (source,)
    ).fetchone()
    return row is not None and row['sequence'] <= manager.frontier.get(row['run'], -1)


def read_record(manager, source, *, body='none', delivered_ids=()):
    from ..information import source_view, model_view

    row = manager.session.store.db.execute(
        'SELECT * FROM evidence WHERE id=?', (source,)
    ).fetchone()
    if row is None:
        raise ValueError(f'Unregistered evidence ID: {source}')
    if not manager._available(source):
        raise ValueError(f'Source beyond request frontier: {source}')
    if (
        manager.purpose == 'prepare'
        and row['run'] == manager.session.episode
        and row['kind'] not in ('known_config', 'task_specification')
    ):
        raise ValueError('Preparation cannot inspect current scene')
    data = manager.session.store.evidence_payload(source)
    source_view(
        row['kind'], data
    )  # Validate availability; compute measurements from the unchanged source.
    manager.session.perception.check_payload(row['kind'], data)
    readout = {}
    if row['kind'] == 'observation':
        state = evidence_state(data)
        view = {
            'grasp_point_dimensions': state['grasp_point_dimensions'],
            'measured_finger_joints_m': data.get('measured_finger_joints_m'),
            'policy_step': data.get('policy_step'),
            'control_elapsed_s': data.get('control_elapsed_s'),
            'after_receipt': data.get('after_receipt'),
            'available_cameras': list(data.get('images', {})),
        }
        if body in ('ee', 'full'):
            view['eef'] = compact_body_state(data)
        if body == 'full':
            view.update(
                body_visual_reference=data.get('body_visual_reference'),
                depth_snapshots=data.get('depth_snapshots'),
            )
    elif row['kind'] == 'receipt':
        view = {
            k: data.get(k)
            for k in (
                'before_observation',
                'execution',
                'executed_actions',
                'planned_actions',
                'failure_type',
            )
        }
        post = manager.session.store.db.execute(
            "SELECT id FROM evidence WHERE run=? AND kind='observation' AND json_extract(payload,'$.after_receipt')=? ORDER BY sequence LIMIT 1",
            (row['run'], source),
        ).fetchone()
        if post and manager._available(post['id']):
            view['post_observation_id'] = post['id']
        decision = manager.session.store.db.execute(
            "SELECT id,payload FROM evidence WHERE run=? AND kind='policy_decision' "
            "AND sequence<? AND (json_extract(payload,'$.call_id')=? OR json_extract(payload,'$.observation_id')=?) "
            "ORDER BY sequence DESC LIMIT 1",
            (row['run'], row['sequence'], data.get('call_id'), data.get('before_observation')),
        ).fetchone()
        request = json.loads(decision['payload']).get('arguments', {}) if decision else None
        endpoints = {data.get('before_observation'), post['id'] if post else None}
        can_measure = (
            body in ('ee', 'full')
            and None not in endpoints
            and all(manager._available(identifier) for identifier in endpoints)
            and endpoints <= (set(delivered_ids) | manager.seen_telemetry)
        )
        view['action_digest'] = digest(
            data,
            before=manager.session.store.evidence_payload(data['before_observation'])
            if can_measure
            else None,
            post=manager.session.store.evidence_payload(post['id']) if can_measure else None,
            physics_dt_s=source_physics_dt(manager.session.store.db, row['run']),
            request=request,
        )
        view['action_digest']['source_refs'] = {
            'before': data.get('before_observation'),
            'receipt': source,
            'post': post['id'] if post and manager._available(post['id']) else None,
            'request': decision['id'] if decision else None,
        }
        if not can_measure:
            view['action_digest'][
                'measurement_read_required'
            ] = 'Read before and post with body=ee/full.'
    elif row['kind'] == 'surface_inspection':
        from ..context import surface_evidence_view

        view, omitted = surface_evidence_view(data, body)
        readout = {
            'body_view': body,
            'omitted_fields': omitted,
            'readout_qualification': 'Use only the delivered fields. body=full reads omitted pad geometry; '
            'a source ID does not mean every original field was delivered. Source guards do not certify textual entailment.',
        }
    elif row['kind'] == 'known_config' and body != 'full':
        view = {
            k: data.get(k)
            for k in ('action_spec', 'coordinate_contract', 'episode_start_reference')
        }
    elif row['kind'] == 'episode_chain':
        view = {
            'summary': {key: value for key, value in data['summary'].items()
                        if key != 'public_model_assessment'},
            'source_run': data['run'],
            'qualification': 'Chain navigation only. Use read_trajectory for bounded receipts and read_evidence for exact physical sources; per-tick trace refs are not decision input.',
        }
    else:
        view = data
    return model_view(
        {'id': source, 'kind': row['kind'], 'sequence': row['sequence'], 'data': view, **readout}
    )


def validate_knowledge_projection(manager, text):
    from ..hybrid import SCHEMA

    return manager.session.get_retrieval_index().prewarm_projection(text, schema=SCHEMA)


def admit_read(manager, result):
    for record in result.get('records', []):
        manager._prepare_layout_consider(record)
        if record.get('view') in ('detail_page', 'statement_page'):
            record_view = record['view'].removesuffix('_page')
            digest = record['content_sha256']
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest)
            ):
                raise ValueError('Invalid immutable page content hash')
            key = (record['layer'], record['id'], record['revision'], record_view, digest)
            if not hasattr(manager, 'read_pages'):
                manager.read_pages = {}
            if not hasattr(manager, 'read_page_lengths'):
                manager.read_page_lengths = {}
            total = record['total_characters']
            offset = record['offset']
            fragment = record['fragment']
            if (
                type(total) is not int
                or type(offset) is not int
                or not isinstance(fragment, str)
                or not 0 <= offset <= offset + len(fragment) <= total
            ):
                raise ValueError('Invalid immutable page bounds')
            if key in manager.read_page_lengths and manager.read_page_lengths[key] != total:
                raise ValueError('Conflicting immutable page length')
            manager.read_page_lengths[key] = total
            pages = manager.read_pages.setdefault(key, {})
            merged = []
            for start, part in sorted(
                [*pages.items(), (offset, fragment)], key=lambda item: item[0]
            ):
                if not merged or start > merged[-1][0] + len(merged[-1][1]):
                    merged.append((start, part))
                    continue
                prior_start, prior = merged[-1]
                prior_end = prior_start + len(prior)
                overlap = min(prior_end, start + len(part)) - start
                if prior[start - prior_start : start - prior_start + overlap] != part[:overlap]:
                    raise ValueError('Conflicting immutable page fragment')
                if start + len(part) > prior_end:
                    merged[-1] = (prior_start, prior + part[prior_end - start :])
            pages.clear()
            pages.update(merged)
            end = 0
            parts = []
            for offset, fragment in sorted(pages.items()):
                if offset != end:
                    break
                parts.append(fragment)
                end += len(fragment)
            if end != record['total_characters']:
                continue
            raw = ''.join(parts)
            if hashlib.sha256(raw.encode()).hexdigest() != digest:
                raise ValueError('Immutable page content hash mismatch')
            record = json.loads(raw)
            if (
                record.get('layer', 'knowledge'),
                record.get('id'),
                record.get('revision'),
                record.get('view'),
            ) != key[:4]:
                raise ValueError('Immutable page identity or view mismatch')
            if record_view == 'statement' and (
                record.get('statement_complete') is not True
                or record.get('complete_record') is not False
            ):
                raise ValueError('Statement pages cannot grant full-detail permission')
            if record_view == 'detail' and record.get('complete_record') is not True:
                raise ValueError('Detail pages must reconstruct a complete record')
        if record.get('layer') in (
            'episode_candidate',
            'public_contract',
            'public_contract_directory',
        ):
            continue
        if (
            record.get('layer') != 'case'
            and record.get('strength')
            and record.get('drill_down') is not None
            and (record.get('statement_complete') or record.get('complete_record'))
        ):
            manager.read_knowledge_versions[record['id']] = max(
                manager.read_knowledge_versions.get(record['id'], -1), record['revision']
            )
            manager._prepare_layout_consider(record, complete=True)
        if record.get('statement_complete') and record.get('layer') != 'case':
            manager.selectable_knowledge[record['id']] = record['revision']
        if record.get('view') in ('statement', 'preview'):
            continue
        if 'kind' in record and 'data' in record:
            if record.get('layer') == 'evidence' and not (
                record.get('view') == 'detail' and record.get('complete_record') is True
            ):
                raise ValueError('Raw evidence pages must reconstruct complete detail')
            manager.allowed.add(record['id'])
            eef = record['data'].get('eef', {})
            if (
                record.get('layer') == 'evidence'
                and record['kind'] == 'observation'
                and eef.get('coordinate_contract_id')
                and eef.get('arms')
            ):
                manager.seen_telemetry.add(record['id'])
        elif record.get('layer') == 'case' and record.get('complete_record') is True:
            manager.visible_revisions[record['id']] = record['revision']
        elif (
            'strength' in record
            and 'drill_down' in record
            and record.get('complete_record') is True
        ):
            manager.visible_knowledge[record['id']] = record['revision']


def evidence_identity(manager, source):
    row = manager.session.store.db.execute(
        'SELECT * FROM evidence WHERE id=?', (source,)
    ).fetchone()
    if row is None or not manager._available(source):
        raise ValueError('Raw continuation source is unavailable')
    identity = {
        'row': dict(row),
        'effective_payload': manager.session.store.evidence_payload(source),
    }
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def evidence_media(manager, records, body, cameras):
    """Validate all requested media before selection; this grants no permission."""
    media = {}
    contracts = {}
    for record in records:
        if record['kind'] != 'observation':
            continue
        data = manager.session.store.evidence_payload(record['id'])
        contract = data.get('canonical_state', {}).get('coordinate_contract')
        if body != 'none' and contract and contract['id'] not in manager.sent_contracts:
            contracts[record['id']] = contract
        from ..media import read_rgb

        media[record['id']] = read_rgb(data.get('images', {}), cameras)
    return media, contracts


def deliver_evidence(manager, result, selected, media):
    """Only the selected response can update image/contract/telemetry reads."""
    if readout.size(result) > 24576:
        raise ValueError('Evidence result JSON exceeds24576 bytes')
    images = [(source, camera, raw) for source in selected for camera, raw in media.get(source, [])]
    if len(images) > 6:
        raise ValueError('Evidence response exceeds6 RGB images')
    db = manager.session.store.db
    receipts = []
    for record in result['records']:
        if record.get('kind') != 'receipt' or 'data' not in record:
            continue
        source = db.execute(
            "SELECT id, run, sequence, kind, path, sha256 FROM evidence WHERE id=? AND kind='receipt'",
            (record['id'],),
        ).fetchone()
        if source is None:
            continue
        action = record['data']['action_digest']
        receipts.append((source, action))
    for source, action in receipts:
        if not action['decision_provenance'].get('stage_plan'):
            continue
        data = manager.session.store.evidence_payload(source['id'])
        approval, proposal, _ = cached_plan_requests(db, source, data)
        if approval is not None:
            original = action['source_refs']
            action['source_refs'] = {**original, 'request': approval['id'],
                **({'proposal': proposal['id']} if proposal is not None else {})}
            if readout.size(result) > 24576:
                action['source_refs'] = original
    for source, action in receipts:
        schedule = summarize_commands(source)
        if schedule is not None:
            action['confirmed_command_schedule'] = schedule
            if readout.size(result) > 24576:
                del action['confirmed_command_schedule']
    from ..media import rgb_parts

    parts = rgb_parts(
        [({'observation_id': source, 'camera': camera}, raw) for source, camera, raw in images],
        temporal_role='explicit_evidence',
    )
    manager.seen_images.update(source for source, _, _ in images)
    manager.sent_contracts.update(result.get('coordinate_contracts', {}))
    for record in result['records']:
        # Pages contain text fragments, not yet a readable EEF observation.
        eef = record.get('data', {}).get('eef', {})
        if (
            record.get('kind') == 'observation'
            and eef.get('coordinate_contract_id')
            and eef.get('arms')
        ):
            manager.seen_telemetry.add(record['id'])
    return result, parts


def read_evidence_page(manager, token, *, first=False, media=None, contracts=None):
    context = getattr(manager, '_evidence_page_context', {}).get(token)
    if context is None or context['owner'] != manager.retrieval_owner:
        raise ValueError('Unknown raw evidence continuation for this manager request')
    if (
        context['episode'] != manager.session.episode
        or context['profile'] != manager.session.perception.name
        or context['purpose'] != manager.purpose
        or context['frontier'] != manager.frontier
    ):
        raise ValueError('Raw evidence continuation scope changed')
    source = context['source']
    if manager._evidence_identity(source) != context['identity']:
        raise ValueError('Raw evidence source changed')
    # Repeat the ordinary source/profile/prepare gate, without recomputing the
    # frozen read view or silently gaining newly read endpoint measurements.
    checked = manager._record(source, body=context['body'], delivered_ids=())
    if not first:
        manager._evidence_media([checked], context['body'], context['cameras'])
        media = {}
        contracts = {}
    base = {}
    if contracts:
        base['coordinate_contracts'] = {c['id']: c for c in contracts.values()}
    if context['remaining']:
        base.update(remaining_selectors=context['remaining'], complete_request=False)
    base[
        'read_qualification'
    ] = 'Immutable raw detail fragments; no raw/telemetry permission until all pages reconstruct the exact record.'
    # page() accounts for its own escaped fragment/token; include every
    # outer field as well. The empty list's brackets are shared.
    page_budget = 24576 - readout.size({**base, 'records': []})
    fragment = readout.page(manager, token, page_budget, owner=manager.retrieval_owner)
    result = {**base, 'records': [fragment]}
    if fragment['continuation']:
        manager._evidence_page_context[fragment['continuation']] = context
    return manager._evidence_deliver(result, [source] if first else [], media or {})


def read_evidence(manager, args, *, max_images=6):
    if type(max_images) is not int or not 0 <= max_images <= 6:
        raise ValueError('Evidence image allowance must be from zero to six')
    if 'continuation' in args and args['continuation'] != '':
        if set(args) != {'continuation'} or not isinstance(args['continuation'], str):
            raise ValueError('Use raw evidence continuation alone; no changed selectors')
        return manager._evidence_page(args['continuation'])
    # Native function replies may include empty values for unused selectors.
    # A real continuation remains exclusive, and cameras=[] still means no RGB.
    args = {
        name: value for name, value in args.items()
        if name != 'continuation' and not (name in ('ids', 'receipts', 'measurements') and value == [])
    }
    if set(args) - {'ids', 'receipts', 'measurements', 'cameras', 'body', 'measurement_body'}:
        raise ValueError('Use exact source selectors')
    if 'measurement_body' in args and not getattr(manager.session, 'separate_measurement_body', False):
        raise ValueError('Use exact source selectors')
    packed = 'receipts' in args or 'measurements' in args
    if packed and 'ids' in args:
        raise ValueError('Choose ids OR receipts/measurements')
    cameras = args.get('cameras', [])
    body = args.get('body', 'none')
    measurement_body = args.get('measurement_body')
    if 'measurement_body' in args and measurement_body not in ('none', 'ee', 'full'):
        raise ValueError('Invalid surface inspection body selector')
    groups = []
    if (
        not isinstance(cameras, list)
        or any(not isinstance(c, str) for c in cameras)
        or body not in ('none', 'ee', 'full')
    ):
        raise ValueError('Invalid camera/body selectors')
    if packed:
        for key, kinds in (
            ('receipts', ('receipt',)),
            ('measurements', ('surface_inspection', 'grasp_offset_measurement')),
        ):
            values = args.get(key, [])
            if (
                not isinstance(values, list)
                or len(values) > 2
                or any(not isinstance(v, str) for v in values)
            ):
                raise ValueError('At most two ' + key + ' per evidence pack')
            for source in values:
                row = manager.session.store.db.execute(
                    'SELECT kind,payload,run FROM evidence WHERE id=?', (source,)
                ).fetchone()
                if row is None or row['kind'] not in kinds or not manager._available(source):
                    raise ValueError(
                        'Pack source must be registered, visible and of the selected kind'
                    )
                data = json.loads(row['payload'])
                before = data.get(
                    {
                        'receipt': 'before_observation',
                        'surface_inspection': 'before_observation_id',
                        'grasp_offset_measurement': 'observation_id',
                    }[row['kind']]
                )
                if not before:
                    raise ValueError('Pack source has no observation endpoint')
                endpoint = manager.session.store.db.execute(
                    "SELECT run FROM evidence WHERE id=? AND kind='observation'", (before,)
                ).fetchone()
                if endpoint is None or endpoint['run'] != row['run']:
                    raise ValueError('Pack observation must belong to the source run')
                members = [before, source]
                if key == 'receipts':
                    post = manager.session.store.db.execute(
                        "SELECT id FROM evidence WHERE run=? AND kind='observation' AND json_extract(payload,'$.after_receipt')=? ORDER BY sequence LIMIT 1",
                        (row['run'], source),
                    ).fetchone()
                    if not post:
                        raise ValueError('Receipt has no registered post observation')
                    members.append(post['id'])
                groups.append((key, source, members))
    else:
        ids = args.get('ids', [])
        if (
            not isinstance(ids, list)
            or not 1 <= len(ids) <= 6
            or any(not isinstance(i, str) for i in ids)
        ):
            raise ValueError('Read one to six sources')
        groups = [('ids', source, [source]) for source in ids]
    ids = list(dict.fromkeys(source for _, _, members in groups for source in members))
    if not 1 <= len(ids) <= (10 if packed else 6):
        raise ValueError('Read one to six sources or a bounded receipt/measurement pack')
    missing = []
    future = []
    source_bodies = {}
    for source in ids:
        row = manager.session.store.db.execute(
            'SELECT kind FROM evidence WHERE id=?', (source,)
        ).fetchone()
        if row is None:
            missing.append(source)
        elif not manager._available(source):
            future.append(source)
        else:
            source_bodies[source] = (
                measurement_body
                if measurement_body is not None and row['kind'] == 'surface_inspection'
                else body
            )
    if missing or future:
        raise ValueError(
            'Evidence request rejected: '
            + json.dumps({'unregistered': missing, 'beyond_request_frontier': future})
        )
    # Validate *all* selectors before a partial response. This intentionally
    # does not authorize endpoint-derived fields using still-unselected IDs.
    checked = [manager._record(source, body=source_bodies[source], delivered_ids=()) for source in ids]
    media, contracts = manager._evidence_media(checked, body, cameras)

    def remaining(offset):
        result = {}
        for key, source, _ in groups[offset:]:
            result.setdefault(key, []).append(source)
        if result:
            result.update(cameras=cameras, body=body)
            if measurement_body is not None:
                result['measurement_body'] = measurement_body
        return result

    def response(selected, offset):
        result = {
            'records': [
                manager._record(source, body=source_bodies[source], delivered_ids=selected)
                for source in selected
            ]
        }
        selected_contracts = {
            contracts[source]['id']: contracts[source] for source in selected if source in contracts
        }
        if selected_contracts:
            result['coordinate_contracts'] = selected_contracts
        if packed:
            result['delivered_sources'] = selected
        if offset < len(groups):
            result.update(remaining_selectors=remaining(offset), complete_request=False)
        return result

    selected = []
    answer = None
    requested = []
    for offset, (_, _, members) in enumerate(groups, 1):
        requested = list(dict.fromkeys([*requested, *members]))
        result = response(requested, offset)
        image_count = sum(len(media.get(source, [])) for source in requested)
        if readout.size(result) <= 24576 and image_count <= max_images:
            selected = requested
            answer = result
    if answer is not None:
        return manager._evidence_deliver(answer, selected, media)
    # Selector metadata shrinks with each prefix, so inspect every bounded
    # prefix before deciding that no whole response fits.
    members = groups[0][2]
    result = response(members, 1)
    image_count = sum(len(media.get(source, [])) for source in members)
    if packed or image_count > max_images:
        hint = (
            ' If compact EEF state and measured endpoint action digests suffice, explicitly choose body=ee; retain full when needed.'
            if body == 'full'
            else ''
        )
        if measurement_body is not None:
            hint += ' Preserve measurement_body for the surface inspection detail.'
        raise ValueError(
            'Pack rejected: text_bytes='
            + str(readout.size(result))
            + '/24576; rgb_images='
            + str(image_count)
            + f'/{max_images}. '
            + 'A single complete group exceeds the response budget; reducing cameras does not reduce record bytes. '
            + 'Read these expanded exact IDs explicitly, preserving needed body/cameras: '
            + json.dumps(members)
            + '.'
            + hint
            + ' No read permission granted.'
        )
    # Only one record too large even on its own is paged. No ordinary
    # following record is fragmented to consume leftover response room.
    alone = {
        k: v for k, v in result.items() if k not in ('remaining_selectors', 'complete_request')
    }
    if readout.size(alone) <= 24576:
        raise ValueError(
            'The complete record fits alone, but remaining-selector metadata exceeds the response budget. '
            + 'Read the first exact ID alone, then the remaining original IDs. No read permission granted.'
        )
    source = members[0]
    record = {
        **result['records'][0],
        'layer': 'evidence',
        'revision': result['records'][0]['sequence'],
        'view': 'detail',
        'complete_record': True,
    }
    token = readout._continuation(manager, record, owner=manager.retrieval_owner)
    if not hasattr(manager, '_evidence_page_context'):
        manager._evidence_page_context = {}
    manager._evidence_page_context[token] = {
        'owner': manager.retrieval_owner,
        'episode': manager.session.episode,
        'profile': manager.session.perception.name,
        'purpose': manager.purpose,
        'frontier': dict(manager.frontier),
        'source': source,
        'identity': manager._evidence_identity(source),
        'body': source_bodies[source],
        'cameras': cameras,
        'remaining': remaining(1),
    }
    return manager._evidence_page(
        token,
        first=True,
        media={source: media.get(source, [])},
        contracts={source: contracts[source]} if source in contracts else {},
    )


def read_target_cases(manager, targets, *, read_experience):
    store = manager.session.store
    if targets is None:
        targets = []
        for row in store.db.execute(
            'SELECT c.id,c.revision FROM claims c JOIN claim_grounding g ON g.revision=c.revision '
            'WHERE g.source_episode=? AND c.revision<=? ORDER BY c.revision DESC',
            (manager.session.episode, manager.revision),
        ):
            latest = library.latest_case(store, row['id'], manager.revision, manager.frontier)
            if latest is None or latest['revision'] != row['revision']:
                continue
            disposition = store.db.execute(
                'SELECT action FROM case_disposition WHERE case_revision=? ORDER BY sequence DESC LIMIT 1',
                (row['revision'],),
            ).fetchone()
            if disposition is None or disposition['action'] == 'defer':
                targets.append(row['id'])
            if len(targets) >= 4:
                break
    if not isinstance(targets, list) or len(targets) > 4 or len(set(targets)) != len(targets):
        raise ValueError('Up to four distinct targeted cases')
    refs = []
    for identifier in targets:
        row = library.latest_case(store, identifier, manager.revision, manager.frontier)
        if row is None:
            raise ValueError('Target outside snapshot')
        refs.append({'id': identifier, 'revision': row['revision']})
    if not refs:
        return {'records': []}
    answer, _ = read_experience(
        manager.session,
        'Organize these exact cases',
        level='case',
        case_refs=refs,
        limit=4,
        budget_bytes=24000,
        frontier=manager.frontier,
        revision=manager.revision,
        knowledge_revision=manager.knowledge_revision,
        version_snapshot={'cases': manager.own_cases, 'knowledge': manager.own_knowledge},
        reader_owner=manager.retrieval_owner,
        track_delivery=False,
        view='detail',
        complete_only=True,
    )
    actual = {'records': [r for r in answer['records'] if r.get('complete_record')]}
    manager._admit(actual)
    from ..readout import note_delivery

    note_delivery(manager.session, manager.retrieval_owner, actual)
    # Only complete delivered cards become targets. Never truncate a case and grant its full version.
    return {**answer, 'records': actual['records']}
