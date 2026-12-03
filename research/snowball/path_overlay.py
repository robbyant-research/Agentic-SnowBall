"""Visualize compiled command FK in the source RGB camera at its measured pose."""
from __future__ import annotations

import hashlib
import io
import json
import time

import numpy as np
from PIL import Image, ImageDraw

from .media import rgb_parts
from .rgb_views import _verified_rgb
from .wrist_guidance import _camera_matrices


NEAR_M = .01
COLORS = {'left': '#49def4', 'right': '#ffb24f'}
RENDERER = 'compiled_grasp_path_v1'


def _clip_pixels(a, b, width, height):
    """Clip one projected segment against the pixel-centre rectangle."""
    delta = b - a
    lo, hi = 0., 1.
    for start, change, limit in zip(a, delta, (width - 1, height - 1)):
        if abs(change) < 1e-12:
            if not 0 <= start <= limit:
                return None
            continue
        near, far = sorted((-start / change, (limit - start) / change))
        lo, hi = max(lo, near), min(hi, far)
        if lo > hi:
            return None
    return a + lo * delta, a + hi * delta


def visible_segment(a, b, k, width, height):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if max(a[2], b[2]) < NEAR_M:
        return None
    if a[2] < NEAR_M:
        a = a + (b - a) * ((NEAR_M - a[2]) / (b[2] - a[2]))
    elif b[2] < NEAR_M:
        b = b + (a - b) * ((NEAR_M - b[2]) / (a[2] - b[2]))
    uv = np.asarray([a, b]) @ k.T
    return _clip_pixels(uv[0, :2] / uv[0, 2], uv[1, :2] / uv[1, 2], width, height)


def render(image, k, v, paths, current_grasps, committed_count, observation_boundaries=()):
    frame = Image.fromarray(image).convert('RGB')
    width, height = frame.size
    draw = ImageDraw.Draw(frame)
    end_markers, start_markers, visibility = [], [], []

    def optical(points):
        return np.asarray(points) @ v[:3, :3].T + v[:3, 3]

    def pixel(point):
        if point[2] < NEAR_M:
            return None
        uv = k @ point
        u, y = uv[:2] / uv[2]
        return (float(u), float(y)) if 0 <= u < width and 0 <= y < height else None

    for index, stage in enumerate(paths):
        for arm, xyz in stage.items():
            camera_path = optical(xyz)
            visible = 0
            for a, b in zip(camera_path, camera_path[1:]):
                if np.array_equal(a, b):
                    continue
                segment = visible_segment(a, b, k, width, height)
                if segment is not None:
                    visible += 1
                    xy = [tuple(p) for p in segment]
                    draw.line(xy, fill='#141922', width=5)
                    draw.line(xy, fill=COLORS[arm], width=3 if index < committed_count else 1)
            startpoint = pixel(camera_path[0])
            if index == 0 and startpoint is not None:
                start_markers.append((startpoint, arm))
            endpoint = pixel(camera_path[-1])
            if endpoint is not None:
                end_markers.append((endpoint, arm, index))
            visibility.append({'stage': index + 1, 'arm': arm,
                'visible_segments': visible, 'command_segments': len(xyz) - 1,
                'end_uv': list(endpoint) if endpoint else None,
                'end_optical_z_m': round(float(camera_path[-1, 2]), 5),
                'observe_after': index in observation_boundaries,
                'requires_later_approval': index >= committed_count})
    if not any(x['visible_segments'] or x['end_uv'] is not None for x in visibility):
        return None, visibility
    for arm, point in current_grasps.items():
        xy = pixel(optical(point))
        if xy is not None:
            u, y = xy
            draw.ellipse((u-4, y-4, u+4, y+4), fill='white', outline='#141922')
    for (u, y), arm in start_markers:
        draw.ellipse((u-6, y-6, u+6, y+6), outline=COLORS[arm], width=2)
    for (u, y), arm, index in end_markers:
        color = COLORS[arm]
        draw.ellipse((u-5, y-5, u+5, y+5), outline=color, width=2)
        draw.text((min(max(1, u+7), width-22), min(max(1, y-9), height-12)),
                  f'{arm[0].upper()}{index+1}' + ('*' if index in observation_boundaries else ''), fill=color, stroke_width=2, stroke_fill='#141922')

    return frame, visibility


def preview(session, plan, camera, paths):
    if not session.perception.calibrated_camera:
        return {'status': 'unavailable', 'reason': 'no_camera_calibration'}, []
    started = time.perf_counter()
    observation = session.current_observation
    if observation['id'] != plan['source_observation']:
        raise RuntimeError('Compiled preview source observation changed')
    data = observation['data']
    source = data.get('images', {}).get(camera)
    if source is None:
        return {'status': 'unavailable', 'reason': 'camera_not_in_current_observation'}, []
    image, _ = _verified_rgb(source)
    k, v = _camera_matrices(data, camera, source, image.shape)
    if k is None or v is None:
        return {'status': 'unavailable', 'reason': 'no_camera_calibration_for_source'}, []
    arms = {arm for stage in paths for arm in stage}
    grasp = {arm: entry['action_pose_world_m_wxyz'][:3]
             for arm, entry in (data.get('canonical_state') or {}).get('arms', {}).items()
             if arm in arms}
    panel, visible = render(image, k, v, paths, grasp, plan['committed_count'],
                            {i for i, stage in enumerate(plan['stages']) if stage['observe_after']})
    if panel is None:
        return {'status': 'unavailable', 'reason': 'no_compiled_grasp_path_in_view',
                'stages': visible}, []
    buffer = io.BytesIO()
    panel.save(buffer, format='JPEG', quality=88)
    raw = buffer.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    matrix_sha = hashlib.sha256(np.asarray(k, dtype='<f8').tobytes() +
                                np.asarray(v, dtype='<f8').tobytes()).hexdigest()
    ref = {'observation_id': observation['id'], 'camera': camera, 'sha256': sha,
           'source_RGB_sha256': source['sha256'], 'plan_id': plan['id'],
           'public_geometry_sha256': {'body': session.dependencies['body'],
                                       'camera_matrices': matrix_sha},
           'command_sha256': plan['command_hashes'], 'renderer': RENDERER,
           'source_resolution_wh': [image.shape[1], image.shape[0]],
           'source_image_origin_in_panel_uv': [0, 0]}
    path = session.trace.root / 'derived' / f'plan_preview_{sha}.jpg'
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise RuntimeError('Immutable compiled preview changed')
    else:
        with path.open('xb') as stream:
            stream.write(raw)
    summary = {'status': 'rendered', 'camera': camera, 'stages': visible, 'sha256': sha,
        'legend': 'Cyan left, orange right, white measured grasp. Open dot: command start. '
                  'L/R + number: stage end. Star: observe after stage. Thin path: later approval required.',
        'qualification': 'Nominal compiled grasp path in the fixed source camera. '
                         'Some path may be outside this view. Read exact pixels on the original RGB. '
                         'No occlusion, future wrist image, clearance or contact is inferred.'}
    session.trace.event('robot_plan_preview', {**ref, **summary,
        'path': str(path), 'image_bytes': len(raw), 'wall_s': time.perf_counter()-started,
        'executed_actions': 0, 'physics_steps': 0})
    return summary, rgb_parts([(ref, raw)], temporal_role='robot_plan_preview')

def preview_compiled(policy, observation, camera):
    session = policy.research
    if not session.perception.calibrated_camera:
        return {'status': 'unavailable', 'reason': 'no_camera_calibration'}, []
    from XPolicyLab.policy.GPT_6_Astra_Direct_EEF import pose

    plan = policy._compiled_plan
    current_joints = observation.state
    paths = []
    for chunk in plan['chunks']:
        stage = {}
        for arm, trace in chunk.meta['trace']['arms'].items():
            if trace.get('target_pose') is None:
                continue
            joint_key = arm + '_arm_joint_state'
            poses = [policy._planner.flange(arm, sample[joint_key])
                     for sample in [current_joints, *(a.data for a in chunk.actions)]]
            stage[arm] = [p[:3] + pose.GRASP_POINT_OFFSET_M * pose.tool_axis(p[3:]) for p in poses]
        paths.append(stage)
        current_joints = chunk.actions[-1].data
    return preview(session, plan, camera, paths)
