"""Validate the measured grasp pose and its observation-time coordinate frame."""

import numpy as np


def grasp_pose(data, arm):
    canonical = data.get('canonical_state') or {}
    frame = (canonical.get('coordinate_contract') or {}).get('id')
    recorded = canonical.get('arms', {}).get(arm, {}).get('action_pose_world_m_wxyz')
    if recorded is None or not frame or data.get('body_measurement_status') == 'unknown':
        raise ValueError('Recorded measured grasp pose unavailable')
    pose = np.asarray(recorded, dtype=float)
    if (pose.shape != (7,) or not np.isfinite(pose).all()
            or not np.isclose(np.linalg.norm(pose[3:]), 1, atol=.01)):
        raise ValueError('Invalid measured grasp pose')
    return pose, frame
