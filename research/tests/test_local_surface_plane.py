"""Geometric checks independent of a simulator adapter."""

import numpy as np
import pytest

from snowball.vision.surface_plane import fit_local_surface_plane


def test_sloping_plane_with_off_center_calibrated_pixels():
    intrinsics = np.array([[250, 9, 300], [0, 270, 210], [0, 0, 1]])
    world_to_optical = np.eye(4)
    world_to_optical[:3, :3] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]
    u0, v0 = 420, 245
    v, u = np.indices((9, 9))
    rays = np.linalg.solve(intrinsics, np.stack((u.ravel() + u0, v.ravel() + v0, np.ones(u.size))))
    optical_normal = np.array([1.2, 0.3, 1])
    depth = (1 / (optical_normal @ rays)).reshape(u.shape).astype(np.float32)
    assert np.ptp(depth) > .005

    result = fit_local_surface_plane(depth, (u0, v0), intrinsics, world_to_optical)
    expected = -world_to_optical[:3, :3].T @ optical_normal
    expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(result['normal_world_xyz'], expected, atol=2e-6)
    assert result['tilt_from_horizontal_deg'] == pytest.approx(np.degrees(np.arccos(abs(expected[2]))), abs=.001)
    assert result['max_optical_z_residual_m'] < 1e-7


def test_patch_with_a_depth_step_has_nonzero_ray_residual():
    intrinsics = np.diag([260, 260, 1])
    depth = np.full((5, 7), .6)
    depth[:, 3:] = .625
    result = fit_local_surface_plane(depth, (20, 30), intrinsics, np.eye(4))
    assert result['max_optical_z_residual_m'] > .008


@pytest.mark.parametrize('depth', [
    np.ones((2, 5)),
    np.ones((1, 1)),
    np.array([[1., 1., 1.], [1., np.nan, 1.], [1., 1., 1.]]),
    np.array([[1., 1., 1.], [1., 1., 1.], [1., 1., 0.]]),
])
def test_partial_patches_and_missing_depth_do_not_report_a_fit(depth):
    assert fit_local_surface_plane(depth, (0, 0), np.eye(3), np.eye(4)) is None
