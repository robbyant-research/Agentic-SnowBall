"""Translate between local image and measured action directions."""

import json

import numpy as np

from .measured_pose import grasp_pose
from .motion_direction import estimate_action_direction, estimate_current_action_direction, estimate_screen_direction
from .screen_history import CURRENT_MOTION_RADIUS_M, collect_anchored, collect_current, load_gray


NAME = 'predict_screen_direction'


def tool(camera):
    from ..knowledge import function

    return function(
        NAME,
        f'Estimate a local direction for {camera} from earlier measured motions and RGB. '
        'Supply exactly one of translation_m to predict image direction or desired_direction_uv '
        'to estimate a unit action direction. An inverse estimate can also use confirmed '
        'movements earlier in this episode. Optional grasp_uv marks the visible jaw centre for an '
        'inverse estimate from consecutive receipts at this observation. Image u points right and v points down. '
        'The action frame is the recorded world-metre frame. Choose displacement and verify '
        'the current scene before moving. This tool executes no controls.',
        {'observation_id': {'type': 'string'},
         'arm': {'type': 'string', 'enum': ['left', 'right']},
         'translation_m': {'type': 'array', 'minItems': 3, 'maxItems': 3, 'items': {'type': 'number'},
                           'description': 'A proposed translation of 5–65 mm in the recorded action frame.'},
         'desired_direction_uv': {'type': 'array', 'minItems': 2, 'maxItems': 2, 'items': {'type': 'number'},
                                  'description': 'Desired image direction as a nonzero signed pixel vector.'},
         'grasp_uv': {'type': 'array', 'minItems': 2, 'maxItems': 2, 'items': {'type': 'integer'},
                      'description': 'Optional jaw centre in full-image pixels for an inverse estimate.'}},
        ['observation_id', 'arm'],
    )


def local_samples(samples, *, scope, position, radius_m=.18):
    """Keep samples within the requested physical scope and radius."""
    return [sample for sample in samples
            if all(sample.get(key) == value for key, value in scope.items())
            and np.linalg.norm(np.asarray(sample['start_xyz_m']) - position) <= radius_m]


def _native_samples(session, camera):
    frontier = session.source_frontier()
    for row in session.store.db.execute(
        """SELECT episodes.run, outline.sequence, json_extract(chain.payload, '$.screen_motion_samples') samples
           FROM episode_records AS episodes
           JOIN evidence AS chain ON chain.id=episodes.chain_ref AND chain.run=episodes.run
           JOIN evidence AS outline ON outline.id=episodes.outline_ref AND outline.run=episodes.run
           WHERE episodes.run!=? AND chain.kind='episode_chain' AND outline.kind='episode_outline'
             AND chain.sequence < outline.sequence
             AND json_type(chain.payload, '$.screen_motion_samples')='array'
           ORDER BY episodes.run""", (session.episode,),
    ):
        if row['sequence'] <= frontier.get(row['run'], -1):
            for sample in json.loads(row['samples']):
                if sample['camera'] == camera:
                    yield {**sample, 'source_episode': row['run']}


def _archived_samples(session, camera):
    db = session.store.db
    tables = {row['name'] for row in db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('episode_records','recovered_screen_motion')"
    )}
    native = {row['receipt']: row for row in _native_samples(session, camera)} if 'episode_records' in tables else {}
    yield from native.values()
    if 'recovered_screen_motion' in tables:
        for row in db.execute(
            'SELECT run,samples FROM recovered_screen_motion WHERE camera=? AND run!=? ORDER BY run',
            (camera, session.episode),
        ):
            for sample in json.loads(row['samples']):
                if sample['receipt'] not in native:
                    yield {**sample, 'source_episode': row['run']}


def _estimate(method, sources, vector, group_by='source_episode'):
    return method([s['translation_m'] for s in sources], [s['screen_delta'] for s in sources],
                  [s[group_by] for s in sources], vector)


def _action_direction(archived, scope, position, sources, vector):
    estimate = _estimate(estimate_action_direction, sources, vector)
    if estimate is not None:
        return estimate, sources, .18

    camera_scope = {key: value for key, value in scope.items() if key != 'arm'}
    for radius in (.18, .30):
        shared = local_samples(archived, scope=camera_scope, position=position, radius_m=radius)
        if len(shared) == len(sources):
            # The preceding scope is included in this one.
            continue
        sources = shared
        estimate = _estimate(estimate_action_direction, sources, vector)
        if estimate is not None:
            return estimate, sources, radius
    return None, sources, .30


def inspect(session, arguments):
    camera = session.screen_direction_camera
    current = session.current_observation
    if camera is None or current is None:
        raise ValueError('Screen direction requires the configured fixed RGB camera')
    keys = set(arguments) if isinstance(arguments, dict) else set()
    forward = 'translation_m' in keys
    anchored = 'grasp_uv' in keys
    field = 'translation_m' if forward else 'desired_direction_uv'
    allowed = {'observation_id', 'arm', field} | ({'grasp_uv'} if anchored and not forward else set())
    if (keys != allowed
            or arguments['observation_id'] != current['id'] or arguments['arm'] not in ('left', 'right')):
        raise ValueError('Choose an arm, the exact current observation and one direction input')
    vector = arguments[field]
    if (not isinstance(vector, list) or len(vector) != (3 if forward else 2)
            or any(type(x) not in (int, float) for x in vector)):
        raise ValueError('Supply a finite numeric direction vector')
    try:
        magnitude = float(np.linalg.norm(np.asarray(vector, dtype=float)))
    except OverflowError:
        raise ValueError('Supply a finite numeric direction vector') from None
    if forward and not .005 <= magnitude <= .065:
        raise ValueError('Use a finite three-vector between 5 and 65 millimetres in the action frame')
    if not forward and (not np.isfinite(magnitude) or magnitude == 0.):
        raise ValueError('Use a finite nonzero two-vector in the image')
    arm = arguments['arm']
    data = current['data']
    image = data.get('images', {}).get(camera)
    pins = data.get('dependencies') or {}
    if not image or not all(pins.get(key) for key in ('body', 'cameras')):
        raise ValueError('The fixed camera and robot identity must be recorded in the current observation')
    start, frame = grasp_pose(data, arm)
    gray = load_gray(session.trace.root, image)
    current_count = None
    if anchored:
        point = arguments['grasp_uv']
        if (not isinstance(point, list) or len(point) != 2 or any(type(v) is not int for v in point)
                or not (0 <= point[0] < gray.shape[1] and 0 <= point[1] < gray.shape[0])):
            raise ValueError('Mark grasp_uv in the exact current full image, as integer pixels')
        active = collect_anchored(session, current, camera, arm, point)
        estimate = _estimate(estimate_current_action_direction, active, vector, group_by='receipt')
        sources = [{**sample, 'source_episode': session.episode} for sample in active]
        history, radius_m, current_count = 'current_episode', CURRENT_MOTION_RADIUS_M, len(sources)
    else:
        scope = {'camera': camera, 'camera_identity': pins['cameras'], 'body': pins['body'],
                 'frame': frame, 'arm': arm, 'image_size_wh': list(gray.shape[::-1])}
        archived = list(_archived_samples(session, camera))
        sources = local_samples(archived, scope=scope, position=start[:3])
        history = 'sealed_episodes'
        if forward:
            estimate = _estimate(estimate_screen_direction, sources, vector)
        else:
            estimate, sources, radius_m = _action_direction(archived, scope, start[:3], sources, vector)
            if estimate is None:
                active = local_samples(collect_current(session, current, camera), scope=scope,
                                       position=start[:3], radius_m=CURRENT_MOTION_RADIUS_M)
                current_count = len(active)
                estimate = _estimate(estimate_current_action_direction, active, vector, group_by='receipt')
                if estimate is not None:
                    history, radius_m = 'current_episode', CURRENT_MOTION_RADIUS_M
                    sources = [{**sample, 'source_episode': session.episode} for sample in active]
    result = {'status': 'estimated' if estimate else 'insufficient_history',
              'observation_id': current['id'], 'image_sha256': image['sha256'], 'camera': camera,
              'arm': arm, 'source_count': len(sources),
              'source_episodes': len({sample['source_episode'] for sample in sources}),
              'executed_actions': 0,
              'qualification': 'Historical RGB motion from a fixed camera. Positive u is right and '
                               'positive v is down. Moving pixels may belong to a different part of the scene.'}
    if not forward:
        result['action_frame'] = frame
        result['source_radius_m'] = radius_m
        result['source_arms'] = sorted({sample['arm'] for sample in sources})
        if estimate is not None:
            result['source_history'] = history
        if current_count is not None:
            result['current_motion_samples'] = current_count
    if anchored:
        result.update(grasp_uv=point, tracking='grasp_anchored',
                      qualification='Tracks start near the marked jaw centre in the current fixed RGB image. '
                                    'The result estimates direction. Check the scene before moving.')
    evidence = {**result, 'estimate': estimate,
        ('proposed_translation_m' if forward else field): vector,
        'sources': [sample['receipt'] for sample in sources]}
    if anchored:
        fields = ('receipt', 'observations', 'image_sha256s', 'grasp_uv_before',
                  'grasp_uv_after', 'coherent_moving_tracks')
        evidence['grasp_tracks'] = [{key: sample[key] for key in fields} for sample in sources]
    ref = session.evidence('screen_direction_estimate', evidence)
    return json.dumps({**result, **(estimate or {}), 'evidence_id': ref['id']}, allow_nan=False)
