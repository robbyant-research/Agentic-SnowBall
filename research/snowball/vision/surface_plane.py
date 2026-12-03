"""Local plane measurements from calibrated, aligned sensor depth."""
from __future__ import annotations

import numpy as np


def fit_local_surface_plane(
    depth_patch_m: np.ndarray,
    first_pixel_uv: tuple[int, int],
    intrinsics: np.ndarray,
    world_to_optical: np.ndarray,
) -> dict | None:
    """Measure the plane normal and residual on the selected pixels."""
    height, width = depth_patch_m.shape
    if min(height, width) < 3 or not np.isfinite(depth_patch_m).all() or np.any(depth_patch_m <= 0):
        return None

    u0, v0 = first_pixel_uv
    center_u = u0 + (width - 1) / 2
    center_v = v0 + (height - 1) / 2
    v, u = np.indices(depth_patch_m.shape, dtype=float)
    pixels = np.column_stack((
        u.ravel() + u0 - center_u,
        v.ravel() + v0 - center_v,
        np.ones(height * width),
    ))
    measured_depth = depth_patch_m.astype(float).ravel()
    # A plane intersects pinhole rays with reciprocal depth affine in pixel position.
    slope_u, slope_v, intercept = np.linalg.lstsq(pixels, 1 / measured_depth, rcond=None)[0]
    fitted_inverse_depth = pixels @ [slope_u, slope_v, intercept]
    if np.any(fitted_inverse_depth <= 0):
        return None

    pixel_plane = [slope_u, slope_v, intercept - slope_u * center_u - slope_v * center_v]
    # Orient the normal toward the camera for a stable sign on visible surfaces.
    optical_normal = -(intrinsics.T @ pixel_plane)
    world_normal = world_to_optical[:3, :3].T @ optical_normal
    world_normal /= np.linalg.norm(world_normal)
    optical_residual = np.abs(1 / fitted_inverse_depth - measured_depth)
    return {
        'normal_world_xyz': world_normal.tolist(),
        'tilt_from_horizontal_deg': float(np.degrees(np.arccos(np.clip(abs(world_normal[2]), 0, 1)))),
        'max_optical_z_residual_m': float(optical_residual.max()),
    }
