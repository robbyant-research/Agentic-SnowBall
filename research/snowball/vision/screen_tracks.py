"""Measure a coherent moving cluster in two images from a fixed camera."""

import numpy as np


def _consistent_tracks(before, after, points):
    import cv2

    forward, seen, error = cv2.calcOpticalFlowPyrLK(
        before, after, points, None, winSize=(21, 21), maxLevel=3,
    )
    if forward is None:
        return np.empty((0, 2))
    backward, found, _ = cv2.calcOpticalFlowPyrLK(
        after, before, forward, None, winSize=(21, 21), maxLevel=3,
    )
    if backward is None:
        return np.empty((0, 2))
    xy = forward[:, 0]
    movement = xy - points[:, 0]
    closure = np.linalg.norm((backward - points)[:, 0], axis=1)
    good = (seen[:, 0].astype(bool) & found[:, 0].astype(bool)
            & np.isfinite(error[:, 0])
            & (closure <= 1.5) & (error[:, 0] <= 15)
            & (xy[:, 0] >= 0) & (xy[:, 0] < after.shape[1])
            & (xy[:, 1] >= 0) & (xy[:, 1] < after.shape[0]))
    return movement[good & np.isfinite(movement).all(axis=1)]


def _dominant_motion(moving, minimum_fraction):
    if len(moving) < 6:
        return None
    distances = np.linalg.norm(moving[:, None, :] - moving[None, :, :], axis=2)
    tolerance = np.maximum(2., .25 * np.linalg.norm(moving, axis=1))
    clusters = distances <= tolerance[:, None]
    best = clusters[int(np.argmax(clusters.sum(axis=1)))]
    return moving[best] if int(best.sum()) >= max(5, minimum_fraction * len(moving)) else None


def coherent_image_translation(before, after):
    """Return a pixel shift supported by stable background and consistent tracks."""
    import cv2

    if before.shape != after.shape:
        return None
    points = cv2.goodFeaturesToTrack(before, maxCorners=300, qualityLevel=.01, minDistance=7)
    if points is None or len(points) < 40:
        return None
    tracks = _consistent_tracks(before, after, points)
    magnitude = np.linalg.norm(tracks, axis=1)
    stationary = int((magnitude <= 1.).sum())
    if stationary < 30 or stationary < .5 * len(tracks):
        return None
    cluster = _dominant_motion(tracks[magnitude >= 2.5], .45)
    if cluster is None:
        return None
    return {'screen_delta': np.median(cluster, axis=0).tolist(),
            'static_tracks': stationary, 'coherent_moving_tracks': len(cluster)}


def observed_image_translation(before, after):
    """Recover motion when newly visible features track better from the after frame."""
    forward = coherent_image_translation(before, after)
    if forward is not None:
        return forward
    backward = coherent_image_translation(after, before)
    if backward is None:
        return None
    return {**backward, 'screen_delta': [-value for value in backward['screen_delta']],
            'tracking_time_order': 'reverse'}


def anchored_image_translation(before, after, anchor_uv):
    """Track a local mark from the later observation to the exact earlier image."""
    import cv2

    if before.shape != after.shape:
        return None
    size_wh = np.asarray(after.shape[::-1])
    point = np.asarray(anchor_uv, dtype=float)
    if not ((0 <= point) & (point < size_wh)).all():
        return None
    radius = max(4, int(round(.08 * min(after.shape))))
    mask = np.zeros_like(after)
    cv2.circle(mask, tuple(np.rint(point).astype(int)), radius, 255, thickness=-1)
    features = cv2.goodFeaturesToTrack(after, maxCorners=100, qualityLevel=.008, minDistance=3, mask=mask)
    if features is None:
        return None
    tracks = _consistent_tracks(after, before, features)
    cluster = _dominant_motion(tracks[np.linalg.norm(tracks, axis=1) >= 1.8], .55)
    if cluster is None:
        return None
    backward_shift = np.median(cluster, axis=0)
    previous_point = point + backward_shift
    if not ((0 <= previous_point) & (previous_point < size_wh)).all():
        return None
    return {'screen_delta': (-backward_shift).tolist(), 'grasp_uv_before': previous_point.tolist(),
            'grasp_uv_after': point.tolist(), 'coherent_moving_tracks': len(cluster)}
