"""Render the original author's text and exact public interval witnesses."""
from __future__ import annotations

from hashlib import sha256
import json

from ..information import model_view
from ..media import read_rgb, rgb_parts
from ..readout import size
from ..state import compact_body_state
from .source_archive import public_record


PAGE_BYTES = 6144
DETAIL_BYTES = 24576
SOURCE_VIEW = 'source_observations'
STAGE_VIEW = 'stage'


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _sequence(identifier, source):
    origin, event = identifier.rsplit(':', 1)
    if origin != source or not event.startswith('e') or not event[1:].isdigit():
        raise ValueError('Stage bounds require exact identifiers in the original source')
    return int(event[1:])


def witness(archive, key):
    stage = archive.index['stages'][key]
    return {'stage_id': key, 'source': stage['source'], 'first_receipt': stage['first_receipt'],
            'last_receipt': stage['last_receipt'], 'member_receipts': stage['members']}


def stage_pointer(archive, key):
    return {'kind': 'original_actor_stage', 'view': STAGE_VIEW, 'witness_id': key,
            'witness': witness(archive, key), **archive.scope_provenance()}


def stage_detail(archive, store, key, frontier):
    stage = archive.index['stages'][key]
    for identifier in stage['members']:
        member = archive.index['members'][identifier]
        receipt = public_record(store, member['physical_witness']['receipt'], 'receipt', stage['source'], frontier)
        if receipt['executed_actions'] != member['executed_actions']:
            raise ValueError('The original stage execution differs from its bound receipt')
    result = {**stage_pointer(archive, key), 'status': 'PASS', 'kind': 'observed_interval',
              'original_actor_statement': stage['authored_statement'],
              'qualification': "Original actor interpretation at its historical source. Ask for exact member "
                               "observations when needed. Judge what applies from current public evidence."}
    if size(result) > DETAIL_BYTES:
        raise ValueError('The complete source stage exceeds its read limit')
    return result


def observation_page(archive, source, cursor, *, bounds=None, frontier=None):
    """Use measured receipt order and the original actor's unedited notes."""
    entries, scopes = [], set()
    for key, stage in archive.index['stages'].items():
        if stage['source'] != source or not stage.get('observation_origin'):
            continue
        receipt, statement = stage['first_receipt'], stage['authored_statement']
        _sequence(receipt, source)
        if (stage['members'] != [receipt] or stage['last_receipt'] != receipt
                or set(statement) != {'scope', 'observation_notes'}
                or not isinstance(statement['scope'], str) or not statement['scope']
                or not isinstance(statement['observation_notes'], list) or not statement['observation_notes']):
            raise ValueError('The original observations lack their exact receipt or words')
        entries.append({'stage': key, 'receipt': receipt.rsplit(':', 1)[1], 'notes': statement['observation_notes']})
        scopes.add(statement['scope'])
    if len(scopes) != 1:
        raise ValueError('Select a source with one admitted observation format')
    entries.sort(key=lambda row: (int(row['receipt'][1:]), row['stage']))
    if bounds is not None:
        low, high = (_sequence(bounds[key], source) for key in ('first_receipt', 'last_receipt'))
        if not low <= high <= frontier[source]:
            raise ValueError('The selected stage crosses the original episode reply frontier')
        entries = [row for row in entries if low <= int(row['receipt'][1:]) <= high]
    first = 0
    if cursor is not None:
        first = next((index + 1 for index, row in enumerate(entries) if row['stage'] == cursor), -1)
        if not 0 < first < len(entries):
            raise ValueError('The continuation lies outside this archive page')
    result = {'kind': 'original_actor_observations', 'status': 'PASS', 'view': SOURCE_VIEW,
              'source': source, 'mode': 'chronological', 'scope': scopes.pop(),
              'entries': [], 'next_after_stage': None, **archive.scope_provenance()}
    if bounds is not None:
        result['stage_range'] = bounds
    for index, row in enumerate(entries[first:], first):
        candidate = {**result, 'entries': [*result['entries'], row],
                     'next_after_stage': row['stage'] if index + 1 < len(entries) else None}
        if size(candidate) > PAGE_BYTES:
            break
        result = candidate
    if not result['entries']:
        raise ValueError('No complete original observations fit this archive view')
    if archive.observations == 'directory':
        result['mode'] = 'directory'
        result['entries'] = [{'stage': row['stage'], 'receipt': row['receipt']} for row in result['entries']]
    return result


def _body(payload):
    view = compact_body_state(payload)
    canonical = payload.get('canonical_state')
    if canonical:
        for arm, measured in canonical['arms'].items():
            if 'action_dimensions' in measured:
                view['arms'][arm]['native_action_dimensions'] = measured['action_dimensions']
        reference = canonical['coordinate_contract'].get('orientation_reference_wxyz')
        if reference is not None:
            view['action_orientation_reference_wxyz'] = reference
            view['action_angle_convention'] = (
                'Recorded native action dimensions use this orientation reference. '
                'Grasp and flange quaternions describe world poses in wxyz order.'
            )
    return view


def interval_detail(archive, store, identifier, view, cameras, frontier):
    member = archive.index['members'][identifier]
    source, refs = member['source'], member['physical_witness']
    before, receipt, after = (
        public_record(store, refs[label], kind, source, frontier)
        for label, kind in (('before', 'observation'), ('receipt', 'receipt'), ('after', 'observation'))
    )
    if (receipt.get('before_observation') != refs['before']['id'] or after.get('after_receipt') != identifier
            or receipt.get('execution') != member['execution'] or receipt.get('executed_actions') != member['executed_actions']
            or receipt.get('policy_stop') or receipt.get('unknown_command') is not None
            or any(endpoint.get('dependencies', {}).get(name) != pin for endpoint in (before, after)
                   for name, pin in archive.index['static_pins'].items())):
        raise ValueError('Historical physical interval differs from its exact executed receipt')
    result = model_view({
        'status': 'PASS', 'kind': 'observed_interval', 'view': view,
        'historical_actor_question': member['actor_question'], 'witness': refs,
        'receipt': {'recorded_execution': receipt['execution'], 'recorded_controls': receipt['executed_actions']},
        'qualification': 'Historical source measurements describe what was observed. Current applicability and object '
                         'effects require independent public evidence.',
        **archive.scope_provenance(),
    })
    parts = []
    if view == 'body':
        result.update(before_measured_body=_body(before), after_measured_body=_body(after))
    else:
        frames = []
        for label, endpoint in (('before', before), ('after', after)):
            for camera, raw in read_rgb(endpoint['images'], cameras):
                identity = {'observation_id': refs[label]['id'], 'camera': camera,
                            'sha256': endpoint['images'][camera]['sha256'], 'source_episode': source,
                            'witness_id': identifier, 'witness_end': label}
                frames.append((identity, raw))
        result['frames'] = [identity for identity, _ in frames]
        parts = rgb_parts(frames, temporal_role='historical_observed_interval')
    result.update(witness_id=identifier, original_actor_observations=member['actor_observations'],
                  original_public_surface_reads=member['surface_reads'])
    if size(result) + sum(len(part['text'].encode()) for part in parts if part['type'] == 'text') > DETAIL_BYTES:
        raise ValueError('Complete public interval witness exceeds the read limit')
    return result, parts
