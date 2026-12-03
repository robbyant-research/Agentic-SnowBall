"""Read-only relations between selected RGB pixels and the named grasp point."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .body_visual import project
from .knowledge import function
from .rgb_views import _load
from .vision.measured_pose import grasp_pose as _grasp
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.pose import orientation_error_deg


MAX_LOCAL_STEP_M = 0.010
MAX_PROBE_RADIUS_M = 0.050
MAX_PROBE_ROTATION_DEG = 0.10

_PIXEL = {'type': 'array', 'minItems': 2, 'maxItems': 2,
          'items': {'type': 'integer'}}


def tool(rgb_probes=True):
    properties = {'observation_id': {'type': 'string'}, 'camera': {'type': 'string'},
                  'arm': {'type': 'string', 'enum': ['left', 'right']}, 'target_uv': _PIXEL,
                  'grasp_uv': _PIXEL}
    description = (
        'Measure a visible point relative to the named grasp. Use full-image integer [u,v]. '
        'Aligned depth and calibration give a world surface point and a relative translation for this capture. '
        'Motion tools take absolute poses. A surface sample does not specify a grasp or orientation. '
        'Without depth, the calibrated ray leaves axial distance unknown. No action is executed.')
    if rgb_probes:
        properties['earlier'] = {'type': 'array', 'minItems': 6, 'maxItems': 8,
            'items': {'type': 'object', 'additionalProperties': False,
                      'properties': {'observation_id': {'type': 'string'}, 'target_uv': _PIXEL},
                      'required': ['observation_id', 'target_uv']}}
        description += (' On the acting wrist, optionally mark grasp_uv and six to eight prior views of the same '
                        'stationary point after small translations with fixed wrist orientation and jaw opening.')
    return function('measure_grasp_offset',
        description, properties,
        ['observation_id', 'camera', 'arm', 'target_uv'])


def _pixel(value, shape):
    if (not isinstance(value, list) or len(value) != 2
            or any(type(x) is not int for x in value)
            or not (0 <= value[0] < shape[1] and 0 <= value[1] < shape[0])):
        raise ValueError('Use integer full-image pixels inside the actual camera image')
    return np.asarray(value, dtype=float)


def _camera_matrices(data, camera, rgb, shape):
    view = (data.get('body_visual_reference') or {}).get('views', {}).get(camera)
    if view is None:
        return None, None
    width, height = shape[1], shape[0]
    if view.get('image_sha256') != rgb['sha256'] or view.get('resolution_wh') != [width, height]:
        raise RuntimeError('Camera calibration does not match the immutable source RGB')
    k = view.get('intrinsics_K')
    if k is not None:
        k = np.asarray(k, dtype=float)
        if (k.shape != (3, 3) or not np.isfinite(k).all()
                or min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1])
                or abs(np.linalg.det(k)) < 1e-9):
            raise RuntimeError('Invalid source camera intrinsics')
    v = view.get('world_to_optical_ros')
    if v is not None:
        v = np.asarray(v, dtype=float)
        if (v.shape != (4, 4) or not np.isfinite(v).all() or not np.allclose(v[3], [0, 0, 0, 1])
                or not np.allclose(v[:3, :3] @ v[:3, :3].T, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(v[:3, :3]), 1, atol=1e-5)):
            raise RuntimeError('Invalid source camera extrinsics')
    return k, v


def _depth_at(ref, uv, rgb_sha, shape):
    if ref is None:
        return None, 'depth_unavailable', None
    if ref.get('aligned_RGB_sha256') != rgb_sha or ref.get('encoding') != 'float32_optical_Z_metres':
        raise RuntimeError('Depth alignment does not match the source RGB')
    raw = Path(ref['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ref['sha256']:
        raise RuntimeError('Immutable depth source changed')
    depth = np.load(io.BytesIO(raw), allow_pickle=False)
    if depth.dtype != np.float32 or depth.shape != shape[:2]:
        raise RuntimeError('Invalid aligned optical-Z array')
    u, v = uv.astype(int)
    patch = depth[max(0, v-1):v+2, max(0, u-1):u+2]
    if not np.isfinite(depth[v, u]) or depth[v, u] <= 0:
        return None, 'invalid_center_depth', None
    neighbourhood = depth[max(0, v-5):v+6, max(0, u-5):u+6]
    valid = np.isfinite(neighbourhood) & (neighbourhood > 0)
    spread = float(np.ptp(neighbourhood[valid]))
    nearby_edge = bool(not valid.all() or spread > max(.010, .03 * float(depth[v, u])))
    if not np.isfinite(patch).all() or (patch <= 0).any() or np.ptp(patch) > .005:
        return None, 'mixed_or_uncertain_depth_patch', nearby_edge
    return float(depth[v, u]), None, nearby_edge


def fit_local_translation(position_m, target_pixels, goal_pixel):
    """Estimate only a local translation within observed directions; no depth inferred."""
    positions = np.asarray(position_m, dtype=float)
    pixels = np.asarray(target_pixels, dtype=float)
    goal = np.asarray(goal_pixel, dtype=float)
    if (positions.ndim != 2 or positions.shape[1] != 3 or not 7 <= len(positions) <= 9
            or pixels.shape != (len(positions), 2) or goal.shape != (2,)
            or not all(np.isfinite(x).all() for x in (positions, pixels, goal))):
        raise ValueError('Expected seven to nine finite synchronized position/pixel samples')
    current = pixels[-1]
    motion = positions - positions[-1]
    shift = pixels - current
    if np.linalg.norm(motion, axis=1).max() > MAX_PROBE_RADIUS_M:
        raise ValueError('Probe history is outside the local motion radius')
    if np.linalg.norm(shift, axis=1).max() > 100:
        raise ValueError('Pixel motion exceeds the local fit radius')
    _, singular, axes = np.linalg.svd(motion, full_matrices=False)
    rank = int(np.count_nonzero(singular > max(.002, singular[0] * .08)))
    if rank < 2 or singular[0] / singular[rank-1] > 10:
        raise ValueError('Need independently excited and well-conditioned measured directions')
    basis = axes[:rank].T
    coords = motion @ basis
    if np.max(np.linalg.norm(motion - coords @ basis.T, axis=1)) > .001:
        raise ValueError('Probe motions do not lie in a stable measured subspace')
    jacobian = np.linalg.lstsq(coords, shift, rcond=None)[0].T
    residuals = []
    for i in range(len(coords)-1):
        kept = np.arange(len(coords)) != i
        if np.linalg.matrix_rank(coords[kept], tol=.001) < rank:
            raise ValueError('Probe directions require independent repeat support')
        fit = np.linalg.lstsq(coords[kept], shift[kept], rcond=None)[0]
        residuals.append(np.linalg.norm(coords[i] @ fit - shift[i]))
    max_error = float(max(residuals))
    if max_error > min(2., .25 * np.linalg.norm(shift, axis=1).max()):
        raise ValueError('Observed pixel response is inconsistent across probes')
    error = goal - current
    if np.linalg.norm(error) < 2:
        return {'status': 'pixel_aligned', 'grasp_minus_target_uv': error.tolist()}
    gains = np.linalg.svd(jacobian, compute_uv=False)
    if gains[-1] < 60 or gains[0] / gains[-1] > 10:
        raise ValueError('Two reliable image response directions are required')
    best = None
    for observed in coords[:-1]:
        size = np.linalg.norm(observed)
        if size < .002:
            continue
        response = jacobian @ observed
        power = response @ response
        if power < 1e-10:
            continue
        # A positive fraction of one measured displacement cannot extrapolate
        # into a different quadrant of the probe history.
        factor = np.clip((error @ response) / power, 0., min(.5, MAX_LOCAL_STEP_M / size))
        residual = np.linalg.norm(error - factor * response)
        if best is None or residual < best[0]:
            best = (residual, factor * observed, min(MAX_LOCAL_STEP_M, .5 * size))
    if best is None or np.linalg.norm(error) - best[0] <= max(1., 2 * max_error):
        raise ValueError('Predicted image improvement is too small for the observed fit uncertainty')
    predicted_residual, correction, local_step = best
    return {'status': 'local_image_translation_estimate',
            'delta_world_m': np.round(basis @ correction, 6).tolist(),
            'grasp_minus_target_uv': error.tolist(), 'predicted_residual_px': round(float(predicted_residual), 3),
            'held_out_max_error_px': round(max_error, 3), 'translation_subspace_rank': rank,
            'image_response_rank': 2, 'max_step_m': round(float(local_step), 6)}


def _probe_history(session, current, camera, arm, rgb_shape, earlier):
    rows = []
    if (not isinstance(earlier, list) or not 6 <= len(earlier) <= 8
            or any(not isinstance(x, dict) or set(x) != {'observation_id', 'target_uv'} for x in earlier)):
        raise ValueError('Provide six to eight earlier marked observations')
    for entry in earlier:
        ident = entry['observation_id']
        if not isinstance(ident, str):
            raise ValueError('Probe observation IDs must be strings')
        image, rgb, _ = _load(session, ident, camera)
        if image.shape != rgb_shape:
            raise ValueError('Probe image resolution changed')
        row = session.store.db.execute('SELECT sequence FROM evidence WHERE id=?', (ident,)).fetchone()
        rows.append((ident, row['sequence'], session.store.evidence_payload(ident),
                     _pixel(entry['target_uv'], rgb_shape), rgb['sha256']))
    rows.append(current)
    seq = [row[1] for row in rows]
    if sorted(set(seq)) != seq:
        raise ValueError('Probe observations must be distinct and in chronological order')
    cur, contract = _grasp(current[2], arm)
    current_jaws = np.asarray(current[2].get('measured_finger_joints_m', {}).get(arm), dtype=float)
    if current_jaws.shape != (2,) or not np.isfinite(current_jaws).all():
        raise ValueError('Probe jaw opening is unknown')
    positions = []
    times = [row[2].get('control_elapsed_s') for row in rows]
    if (any(type(x) not in (int, float) or not np.isfinite(x) for x in times)
            or any(b <= a for a, b in zip(times, times[1:])) or times[-1] - times[0] > 8.):
        raise ValueError('Probe observations must span at most eight seconds of measured control time')
    for i, (ident, _, payload, _, _) in enumerate(rows):
        pose, frame = _grasp(payload, arm)
        jaws = np.asarray(payload.get('measured_finger_joints_m', {}).get(arm), dtype=float)
        if (frame != contract or payload.get('dependencies') != current[2].get('dependencies')
                or orientation_error_deg(pose[3:], cur[3:]) > MAX_PROBE_ROTATION_DEG
                or jaws.shape != (2,) or not np.allclose(jaws, current_jaws, atol=.0005, rtol=0)):
            raise ValueError('Probe frame, wrist orientation, dependencies or jaws changed')
        positions.append(pose[:3])
        if i:
            receipt = payload.get('after_receipt')
            row = session.store.db.execute('SELECT kind,run,sequence FROM evidence WHERE id=?', (receipt,)).fetchone()
            if (row is None or row['kind'] != 'receipt' or row['run'] != session.episode
                    or not rows[i-1][1] < row['sequence'] < seq[i]):
                raise ValueError('Probe transitions require actual same-episode motion receipts')
            transition = session.store.evidence_payload(receipt)
            if (transition.get('before_observation') != rows[i-1][0]
                    or transition.get('executed_actions', 0) <= 0
                    or transition.get('unknown_command') or transition.get('failure_type')
                    or transition.get('execution') != 'complete'
                    or transition.get('tracking', {}).get('status') != 'tracked'):
                raise ValueError('Probe transitions require consecutive tracked observations')
    return positions, [x[3] for x in rows], [{'observation_id': x[0], 'rgb_sha256': x[4]} for x in rows]


def measure(session, arguments):
    allowed = {'observation_id', 'camera', 'arm', 'target_uv', 'grasp_uv', 'earlier'}
    if not isinstance(arguments, dict) or set(arguments) - allowed:
        raise ValueError('Unknown grasp-offset arguments')
    if 'earlier' in arguments and session.perception.calibrated_camera:
        raise ValueError('Probe-based estimation is available on the RGB-only profile')
    observation = session.current_observation
    if observation is None or arguments.get('observation_id') != observation['id']:
        raise ValueError('Use the exact current observation')
    camera, arm = arguments['camera'], arguments['arm']
    if not isinstance(camera, str) or arm not in ('left', 'right'):
        raise ValueError('Choose an available camera and left or right arm')
    ident, data = observation['id'], observation['data']
    image, rgb, _ = _load(session, ident, camera)
    uv = _pixel(arguments['target_uv'], image.shape)
    grasp = _pixel(arguments['grasp_uv'], image.shape) if 'grasp_uv' in arguments else None
    base = {'observation_id': ident, 'camera': camera, 'arm': arm, 'source_rgb_sha256': rgb['sha256'],
            'target_uv': uv.astype(int).tolist(), 'executed_actions': 0,
            'orientation_delta_deg': None}
    try:
        pose, frame = _grasp(data, arm)
    except ValueError:
        pose = None
    k, v = (_camera_matrices(data, camera, rgb, image.shape)
            if session.perception.calibrated_camera else (None, None))
    z, why, nearby_edge = (None, 'depth_unavailable', None)
    if session.perception.depth:
        depth = (data.get('depth_snapshots') or {}).get(camera)
        z, why, nearby_edge = _depth_at(depth, uv, rgb['sha256'], image.shape)
        if depth is not None:
            base['source_depth_sha256'] = depth['sha256']
    if z is not None:
        base['optical_z_m'] = z
    if nearby_edge is not None:
        base['depth_discontinuity_within_5px'] = nearby_edge
    ray = np.linalg.solve(k, [*uv, 1.]) if k is not None else None
    calibrated = ray is not None and v is not None
    if calibrated:
        optical_to_world = v[:3, :3].T
        if z is not None and pose is not None:
            target = optical_to_world @ (ray * z - v[:3, 3])
            delta = target - pose[:3]
            return {**base, 'status': 'metric_surface_offset', 'coordinate_contract_id': frame,
                    'target_world_xyz_m': target.round(6).tolist(),
                    'grasp_world_xyz_m': pose[:3].round(6).tolist(),
                    'delta_world_m': delta.round(6).tolist(), 'distance_m': round(float(np.linalg.norm(delta)), 6),
                    'qualification': 'Absolute surface point and translation relative to the named grasp at this capture only. Recheck RGB near a depth discontinuity. No target rotation, grasp or clearance is inferred.'}
        origin = -optical_to_world @ v[:3, 3]
        direction = optical_to_world @ (ray / np.linalg.norm(ray))
        base.update(status='bearing_only', depth_status=why or 'measured_grasp_pose_unavailable',
                    ray_origin_world_m=origin.round(6).tolist(),
                    ray_direction_world=direction.round(6).tolist(),
                    qualification='Calibrated bearing. Distance along the ray and target rotation are unknown.')
        base['axial_relation'] = 'unknown'
        if pose is not None:
            base['coordinate_contract_id'] = frame
            distance_along_ray = float((pose[:3] - origin) @ direction)
            base['closest_point_on_forward_ray'] = distance_along_ray > 0
            if distance_along_ray > 0:
                delta = origin + distance_along_ray * direction - pose[:3]
                base['perpendicular_grasp_to_ray_world_m'] = delta.round(6).tolist()
        if grasp is None and pose is not None:
            projection = project([pose[:3]], k, v, (image.shape[1], image.shape[0]))[0]
            if projection['in_image']:
                grasp = np.asarray(projection['pixel_uv'])
    elif ray is not None:
        base.update(status='optical_bearing_only', depth_status=why,
                    ray_direction_optical_ros=(ray / np.linalg.norm(ray)).round(6).tolist(),
                    qualification='Camera-only ROS axes: right, down, forward. Do not use as world motion coordinates.')
        if z is not None:
            base.update(status='optical_surface_only', target_optical_xyz_m=(ray*z).round(6).tolist())
    elif z is not None:
        base.update(status='optical_depth_only',
                    qualification='Optical-axis Z at the marked pixel. Do not use as a world motion distance.')
    else:
        base.update(status='unobservable', qualification='A pixel alone has no world displacement.')
    if grasp is None:
        return base
    base.update(grasp_uv=grasp.tolist(), target_minus_grasp_uv=(uv-grasp).tolist(),
                grasp_pixel_source='actor_marked' if 'grasp_uv' in arguments else 'calibrated_measured_grasp')
    if base['status'] == 'unobservable':
        base.update(status='pixel_offset_only', qualification='Pixel difference from the marked grasp point. World translation requires measured local image response or calibration.')
    if 'earlier' not in arguments or camera != f'cam_{arm}_wrist':
        return base
    try:
        current = (ident, observation['sequence'], data, uv, rgb['sha256'])
        positions, pixels, sources = _probe_history(session, current, camera, arm, image.shape, arguments['earlier'])
        estimate = fit_local_translation(positions, pixels, grasp)
    except ValueError as error:
        return {**base, 'local_estimate_status': 'unavailable', 'reason': str(error)}
    return {**base, **estimate, 'probe_sources': sources, 'coordinate_contract_id': frame,
            'qualification': 'Conditional local interpolation toward a sampled position. The marked landmark must be stationary and match every capture. Pixel alignment leaves depth unresolved. No rotation, contact or clearance is inferred. Re-observe after motion.'}


def inspect(session, arguments):
    result = measure(session, arguments)
    fields = ('body', 'cameras', 'depth') if session.perception.calibrated_camera else ('body', 'cameras')
    pins = {name: session.current_observation['data'].get('dependencies', {}).get(name) for name in fields}
    reference = session.evidence('grasp_offset_measurement', {**result, 'dependencies': pins})
    return json.dumps({**result, 'evidence_id': reference['id']}, allow_nan=False)
