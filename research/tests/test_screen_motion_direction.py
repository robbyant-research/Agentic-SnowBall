import unittest

import numpy as np

from snowball.vision.motion_direction import (
    estimate_action_direction, estimate_current_action_direction, estimate_screen_direction,
)


class ScreenMotionDirectionTests(unittest.TestCase):
    def setUp(self):
        self.translations = np.tile(np.array([[0.02, 0., 0.], [0., -0.03, 0.], [-0.02, 0., 0.]]), (3, 1))
        self.shifts = self.translations[:, :2] @ np.array([[600., 100.], [-50., 500.]])
        self.episodes = ['a'] * 3 + ['b'] * 3 + ['c'] * 3

    def test_uses_signed_local_projection(self):
        result = estimate_screen_direction(self.translations.tolist(), self.shifts.tolist(), self.episodes,
                                           [-.01, 0., 0.])
        expected = np.array([-600., -100.])
        np.testing.assert_allclose(result['direction_uv'], expected / np.linalg.norm(expected))
        self.assertLess(result['leave_one_run_out_max_angle_deg'], .0001)

    def test_abstains_outside_the_verified_span_or_without_independent_sources(self):
        self.assertIsNone(estimate_screen_direction(self.translations, self.shifts, self.episodes, [0., 0., .02]))
        self.assertIsNone(estimate_screen_direction(self.translations[:6], self.shifts[:6], self.episodes[:6],
                                                    [.02, 0., 0.]))
        self.assertIsNone(estimate_screen_direction([], [], [], [.02, 0., 0.]))

    def test_rejects_a_direction_dependent_on_one_episode(self):
        shifts = self.shifts.copy()
        shifts[6:] = np.column_stack((-shifts[6:, 1], shifts[6:, 0]))
        self.assertIsNone(estimate_screen_direction(self.translations, shifts, self.episodes, [.02, 0., 0.]))
        self.assertIsNone(estimate_action_direction(self.translations, shifts, self.episodes, [1., 0.]))

    def test_inverts_the_observed_perspective_with_the_intended_sign(self):
        desired = [-2., 1.]
        map_uv = np.array([[600., 100.], [-50., 500.]])
        expected = np.append(np.linalg.solve(map_uv.T, desired), 0.)
        expected /= np.linalg.norm(expected)
        result = estimate_action_direction(self.translations, self.shifts, self.episodes, desired)
        np.testing.assert_allclose(result['direction_xyz'], expected)
        self.assertLess(result['leave_one_run_out_max_screen_error_deg'], .0001)

    def test_inversion_requires_two_useful_screen_axes(self):
        shifts = self.translations[:, :2] @ np.array([[600., 100.], [12., 2.]])
        self.assertIsNone(estimate_action_direction(self.translations, shifts, self.episodes, [1., 1.]))

    def test_current_episode_rejects_a_conflicting_held_out_motion(self):
        translations = np.asarray([[.02, 0.,0.],[-.02,0.,0.],[0.,.02,0.],[0.,-.02,0.]])
        image = translations[:, :2] * 600.
        receipts = ['a', 'b', 'c', 'd']
        self.assertIsNotNone(estimate_current_action_direction(translations, image, receipts, [1., 1.]))
        image[1] *= -1.
        self.assertIsNone(estimate_current_action_direction(translations, image, receipts, [1., 1.]))
