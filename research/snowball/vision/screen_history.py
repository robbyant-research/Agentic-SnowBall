"""Collect fixed-camera motion examples from public, confirmed receipt endpoints."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from ..public_events import read_policy_event
from ..state import compare_states
from .measured_pose import grasp_pose
from .screen_tracks import anchored_image_translation, observed_image_translation


CURRENT_MOTION_RADIUS_M = .12
MAX_ANCHORED_RECEIPTS = 8


def _single_arm_translation(before, after):
    pins = before.get('dependencies') or {}
    if pins != after.get('dependencies') or not all(pins.get(k) for k in ('body', 'cameras')):
        return None
    try:
        starts = {arm: grasp_pose(before, arm) for arm in ('left', 'right')}
        for arm in starts:
            grasp_pose(after, arm)
    except (TypeError, ValueError):
        return None
    comparison = compare_states(before, after)
    if comparison['coordinate_comparison'] != 'same_recorded_contract':
        return None
    difference = comparison['measured_differences']
    for arm in starts:
        fingers = np.asarray(difference[arm].get('finger_displacement_current_minus_source_m'),
                             dtype=float)
        if (difference[arm]['orientation_difference_deg'] > .10 or fingers.shape != (2,)
                or not np.all(np.abs(fingers) <= .0005)):
            return None
    translations = {arm: difference[arm]['grasp_position_current_minus_source_m'] for arm in starts}
    distances = {arm: float(np.linalg.norm(delta)) for arm, delta in translations.items()}
    longest, shortest = sorted(distances, key=distances.get, reverse=True)
    if not .005 <= distances[longest] <= .065 or distances[shortest] > .001:
        return None
    pose, frame = starts[longest]
    return {'arm': longest, 'start_xyz_m': pose[:3].tolist(), 'frame': frame,
            'body': pins['body'], 'camera_identity': pins['cameras'],
            'translation_m': translations[longest]}


def _bounded_receipt(before, receipt, after):
    command = receipt['payload']
    start, end = before['payload'], after['payload']
    actions = command.get('executed_actions')
    return (before['sequence'] < receipt['sequence'] < after['sequence']
            and type(actions) is int and actions > 0
            and command.get('unknown_command') is None and not command.get('policy_stop')
            and command.get('execution') in ('complete', 'partial')
            and type(command.get('env_start')) is int and type(command.get('env_end')) is int
            and command['env_end'] - command['env_start'] == actions
            and start.get('env_step') == command['env_start'] and end.get('env_step') == command['env_end']
            and type(command.get('physics_start')) is int and type(command.get('physics_end')) is int
            and command['physics_end'] > command['physics_start']
            and start.get('capture_timing', {}).get('physics_step_after') == command['physics_start']
            and end.get('capture_timing', {}).get('physics_step_after') == command['physics_end'])


def load_gray(run, image):
    """Decode an observation's original RGB archive using its registered hash."""
    import cv2

    file = Path(image['path']).resolve()
    if not file.is_relative_to(run):
        raise RuntimeError('The public RGB path is outside its source run')
    raw = file.read_bytes()
    if sha256(raw).hexdigest() != image['sha256']:
        raise RuntimeError('The public RGB archive changed')
    gray = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError('The public RGB archive cannot be decoded')
    return gray


def _confirmed_pairs(run, references):
    """Pair each receipt with its indexed start and earliest accepted end frame."""
    observations, receipts, after_by_receipt = {}, {}, {}
    for ref in references:
        if ref['visibility'] != 'policy' or ref['kind'] not in ('observation', 'receipt'):
            continue
        if Path(ref['path']).parent != run / 'events':
            continue
        event = read_policy_event(run, ref)
        if ref['kind'] == 'observation':
            observations[ref['id']] = event
            after_by_receipt.setdefault(event['payload'].get('after_receipt'), event)
        else:
            receipts[ref['id']] = event
    for identity, receipt in receipts.items():
        before = observations.get(receipt['payload'].get('before_observation'))
        after = after_by_receipt.get(identity)
        if before is not None and after is not None and _bounded_receipt(before, receipt, after):
            yield before, receipt, after


def collect(run, references, camera, *, track_cache=None):
    """Use the earliest public post-observation for each confirmed receipt."""
    run = Path(run).resolve()
    samples = []
    for before, receipt, after in _confirmed_pairs(run, references):
        measured = _single_arm_translation(before['payload'], after['payload'])
        images = [frame['payload'].get('images', {}).get(camera) for frame in (before, after)]
        if measured is None or not all(images):
            continue
        key = tuple(image['sha256'] for image in images)
        if track_cache is not None and key in track_cache:
            shift, dimensions = track_cache[key]
        else:
            first, last = (load_gray(run, image) for image in images)
            shift = observed_image_translation(first, last)
            dimensions = list(first.shape[::-1])
            if track_cache is not None:
                track_cache[key] = shift, dimensions
        if shift is not None:
            samples.append({**measured, **shift, 'camera': camera, 'image_size_wh': dimensions,
                            'receipt': receipt['id'], 'observations': [before['id'], after['id']],
                            'image_sha256s': [image['sha256'] for image in images]})
    return samples


def _current_references(session, current):
    return [
        {**dict(row), 'visibility': 'policy'}
        for row in session.store.db.execute(
            """SELECT id,kind,sequence,path,sha256 FROM evidence
               WHERE run=? AND sequence<=? AND kind IN ('observation','receipt') ORDER BY sequence""",
            (session.episode, current['sequence']),
        )
    ]


def collect_current(session, current, camera):
    """Re-read the exact public endpoints through this observation, within one run."""
    references = _current_references(session, current)
    if sum(row['kind'] == 'receipt' for row in references) < 4:
        return []
    return collect(session.trace.root, references, camera, track_cache=session.screen_motion_tracks)


def collect_anchored(session, current, camera, arm, anchor_uv):
    """Follow the marked point through consecutive same-arm receipt endpoints."""
    run = Path(session.trace.root).resolve()
    references = _current_references(session, current)
    if sum(row['kind'] == 'receipt' for row in references) < 4:
        return []
    pairs = {after['id']: (before, receipt, after)
             for before, receipt, after in _confirmed_pairs(run, references)}
    position, _ = grasp_pose(current['data'], arm)
    samples = []
    endpoint_id = current['id']
    point = anchor_uv
    for _ in range(MAX_ANCHORED_RECEIPTS):
        pair = pairs.get(endpoint_id)
        if pair is None:
            break
        before, receipt, after = pair
        measured = _single_arm_translation(before['payload'], after['payload'])
        images = [frame['payload'].get('images', {}).get(camera) for frame in (before, after)]
        if (measured is None or measured['arm'] != arm or not all(images)
                or np.linalg.norm(np.asarray(measured['start_xyz_m']) - position[:3]) > CURRENT_MOTION_RADIUS_M):
            break
        first, last = (load_gray(run, image) for image in images)
        shift = anchored_image_translation(first, last, point)
        if shift is None:
            break
        samples.append({**measured, **shift, 'receipt': receipt['id'], 'observations': [before['id'], after['id']],
                        'image_sha256s': [image['sha256'] for image in images]})
        endpoint_id = before['id']
        point = shift['grasp_uv_before']
    return samples[::-1]
