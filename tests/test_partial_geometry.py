"""Three REAL input-ray recovery on the pinned simulator's lamp geometry.

Numeric fixtures project source radial/tangential lamps through the calibrated
camera; recovery always receives exactly three pixels, never a fabricated fourth.
These are geometry checks, not evidence of a native complex-scene firing pass.
"""
from itertools import permutations
import math
import unittest

import cv2
import numpy as np

from energy_aim import simulation_geometry as sg
from energy_aim.partial_geometry import recover_partial_target, recover_active_motion_target


class PartialGeometryTests(unittest.TestCase):
    def setUp(self):
        self.K = sg.nominal_camera_matrix()

    def source_lamps(self, side, theta=.4, radius=.35, lamp_scale=1., cross_rotation=0.):
        sign = -1. if side == 'blue' else 1.
        target = np.array([radius*math.cos(theta), sign*.116, .928+radius*math.sin(theta)])
        light_center = target.copy()
        light_center[1] = sign*.128
        radial = np.array([math.cos(theta), 0., math.sin(theta)])
        tangent = np.array([-math.sin(theta), 0., math.cos(theta)])
        points = np.array([light_center+.0475*lamp_scale*(
            math.cos(cross_rotation+j*math.pi/2)*radial+
            math.sin(cross_rotation+j*math.pi/2)*tangent) for j in range(4)])
        return target, points

    def feedback(self, side, yaw=.12, pitch=.22, with_quaternion=False):
        result = dict(yaw=yaw, pitch=pitch)
        if with_quaternion:
            az = yaw+(0. if side == 'blue' else math.pi)
            c1, s1 = math.cos(az/2), math.sin(az/2)
            c2, s2 = math.cos(pitch/2), math.sin(pitch/2)
            result['q'] = [c1*c2, c1*s2, s1*s2, s1*c2]
        return result

    def project(self, side, points, feedback, dist=None):
        pose = sg.camera_pose(side, feedback['yaw'], feedback['pitch'], feedback.get('q'))
        camera = (pose['R_world_camera'].T@(points-pose['camera_world_m']).T).T
        self.assertTrue(np.all(camera[:, 2] > 0))
        return cv2.projectPoints(camera, np.zeros(3), np.zeros(3), self.K,
                                 np.zeros(5) if dist is None else dist)[0].reshape(-1, 2)

    def test_both_sides_all_four_missing_arms_and_camera_poses(self):
        for side in ('blue', 'red'):
            for missing in range(4):
                for yaw, pitch in [(0., .18), (.14, .31), (-.18, .10)]:
                    with self.subTest(side=side, missing=missing, yaw=yaw, pitch=pitch):
                        feedback = self.feedback(side, yaw, pitch)
                        target, points = self.source_lamps(side, theta=.25+.23*missing)
                        kept = [j for j in range(4) if j != missing]
                        observed = points[kept]
                        pixels = self.project(side, observed, feedback)
                        result = recover_partial_target(pixels, self.K, np.zeros(5), side, feedback)
                        self.assertIsNotNone(result)
                        np.testing.assert_allclose(result['target_world_m'], target, atol=1e-9)
                        np.testing.assert_allclose(result['observed_world_m'], observed, atol=1e-9)
                        self.assertEqual(result['observed_world_m'].shape, (3, 3))
                        self.assertEqual(tuple(result['observed_slot_ids']), tuple(kept))
                        self.assertFalse(result['full_pnp_pose'])
                        self.assertEqual(result['geometry_method'], 'source_plane_three_lamp')
                        self.assertLess(result['max_slot_residual_m'], 1e-9)
                        self.assertAlmostEqual(result['opposite_distance_m'], .095)

    def test_input_order_does_not_change_center_and_preserves_observed_slot_order(self):
        target, points = self.source_lamps('blue', theta=-.75)
        feedback = self.feedback('blue')
        for indices in permutations([0, 1, 2]):
            pixels = self.project('blue', points[list(indices)], feedback)
            result = recover_partial_target(pixels, self.K, None, 'blue', feedback)
            self.assertIsNotNone(result)
            np.testing.assert_allclose(result['target_world_m'], target, atol=1e-9)
            self.assertEqual(tuple(result['observed_slot_ids']), indices)

    def test_center_is_opposite_pair_midpoint_not_mean_of_three_lamps(self):
        target, points = self.source_lamps('blue', theta=.7)
        feedback = self.feedback('blue')
        pixels = self.project('blue', points[[0, 1, 2]], feedback)
        result = recover_partial_target(pixels, self.K, None, 'blue', feedback)
        np.testing.assert_allclose(result['target_world_m'], target, atol=1e-9)
        mean = result['observed_world_m'].mean(axis=0)
        mean[1] = target[1]
        self.assertGreater(float(np.linalg.norm(mean-target)), .015)
        observed = result['observed_world_m']
        np.testing.assert_allclose((observed[0]+observed[2])/2,
                                   [target[0], -.128, target[2]], atol=1e-9)

    def test_distortion_and_feedback_quaternion_both_teams(self):
        distortion = np.array([-.08, .02, .001, -.0005, .002])
        for side in ('blue', 'red'):
            target, points = self.source_lamps(side, theta=.95)
            feedback = self.feedback(side, -.13, .29, with_quaternion=True)
            pixels = self.project(side, points[[0, 2, 3]], feedback, distortion)
            result = recover_partial_target(pixels, self.K, distortion, side, feedback)
            self.assertIsNotNone(result)
            np.testing.assert_allclose(result['target_world_m'], target, atol=2e-7)
            np.testing.assert_allclose(result['observed_world_m'], points[[0, 2, 3]], atol=2e-7)

    def test_independent_pixel_noise_keeps_small_metric_residual(self):
        rng = np.random.default_rng(20261203)
        errors = []
        for side in ('blue', 'red'):
            for missing in range(4):
                target, points = self.source_lamps(side, theta=-.8+.35*missing)
                feedback = self.feedback(side, .07, .20, with_quaternion=side == 'red')
                kept = [j for j in range(4) if j != missing]
                pixels = self.project(side, points[kept], feedback)
                pixels += rng.normal(0, .65, pixels.shape)
                result = recover_partial_target(pixels, self.K, np.zeros(5), side, feedback)
                self.assertIsNotNone(result)
                error = float(np.linalg.norm(result['target_world_m']-target))
                errors.append(error)
                self.assertLess(error, .003)
                self.assertLess(result['max_slot_residual_m'], .008)
        self.assertLess(float(np.mean(errors)), .002)

    def test_wrong_lamp_scale_is_rejected(self):
        feedback = self.feedback('blue')
        for scale in (.6, 1.4, 1000.):
            _, points = self.source_lamps('blue', lamp_scale=scale)
            pixels = self.project('blue', points[[0, 1, 2]], feedback)
            self.assertIsNone(recover_partial_target(pixels, self.K, None, 'blue', feedback))

    def test_arbitrarily_rotated_t_shape_is_rejected_by_radial_slots(self):
        for side in ('blue', 'red'):
            feedback = self.feedback(side)
            for angle in (math.radians(20), math.radians(-25), math.radians(45)):
                _, points = self.source_lamps(side, cross_rotation=angle)
                pixels = self.project(side, points[[0, 1, 2]], feedback)
                # Distances and orthogonality still form a perfect T. Only the
                # source radial/tangential relation can reject this arrangement.
                self.assertIsNone(recover_partial_target(pixels, self.K, None, side, feedback))

    def test_quarter_turn_is_same_cross_with_relabelled_slots(self):
        target, points = self.source_lamps('blue', cross_rotation=math.pi/2)
        feedback = self.feedback('blue')
        result = recover_partial_target(self.project('blue', points[[0, 1, 2]], feedback),
                                        self.K, None, 'blue', feedback)
        self.assertIsNotNone(result)
        np.testing.assert_allclose(result['target_world_m'], target, atol=1e-9)
        self.assertEqual(tuple(result['observed_slot_ids']), (1, 2, 3))

    def test_non_cross_three_points_and_duplicate_lamps_are_rejected(self):
        target, points = self.source_lamps('blue')
        feedback = self.feedback('blue')
        radial = np.array([math.cos(.4), 0., math.sin(.4)])
        tangent = np.array([-math.sin(.4), 0., math.cos(.4)])
        center = np.array([target[0], -.128, target[2]])
        skew = np.array([center+.0475*radial, center-.0475*radial,
                         center+.0475*(.8*radial+.6*tangent)])
        collinear = np.array([center+.0475*radial, center-.0475*radial, center])
        for observed in (skew, collinear, points[[0, 0, 1]]):
            pixels = self.project('blue', observed, feedback)
            self.assertIsNone(recover_partial_target(pixels, self.K, None, 'blue', feedback))

    def test_outside_source_orbit_is_rejected(self):
        feedback = self.feedback('blue')
        for radius in (.20, .42):
            _, points = self.source_lamps('blue', radius=radius)
            pixels = self.project('blue', points[[0, 1, 2]], feedback)
            self.assertIsNone(recover_partial_target(pixels, self.K, None, 'blue', feedback))

    def test_nan_wrong_counts_and_bad_distortion_are_rejected(self):
        _, points = self.source_lamps('blue')
        feedback = self.feedback('blue')
        pixels = self.project('blue', points[[0, 1, 2]], feedback)
        for bad in (pixels[:2], np.vstack([pixels, pixels[0]]), pixels.reshape(-1),
                    np.full((3, 2), np.nan), np.full((3, 2), np.inf)):
            self.assertIsNone(recover_partial_target(bad, self.K, None, 'blue', feedback))
        self.assertIsNone(recover_partial_target(pixels, self.K, [0, 0, 0], 'blue', feedback))
        self.assertIsNone(recover_partial_target(pixels, self.K, [np.nan]*5, 'blue', feedback))
        bad_K = self.K.copy();bad_K[0, 0] = np.nan
        with self.assertRaises(ValueError):
            recover_partial_target(pixels, bad_K, None, 'blue', feedback)
        with self.assertRaises(ValueError):
            recover_partial_target(pixels, self.K, None, 'blue', dict(yaw=np.nan, pitch=.2))
        with self.assertRaises(ValueError):
            recover_partial_target(pixels, self.K, None, 'blue', dict(yaw=0., pitch=.2, q=[np.nan]*4))

    def test_backward_camera_rays_do_not_intersect_front_target_plane(self):
        _, points = self.source_lamps('blue')
        feedback = self.feedback('blue')
        pixels = self.project('blue', points[[0, 1, 2]], feedback)
        self.assertIsNone(recover_partial_target(pixels, self.K, None, 'blue', dict(yaw=math.pi, pitch=0.)))

    def test_active_two_lamps_both_sides_rotor_angles_and_feedback_poses(self):
        for side in ('blue', 'red'):
            for theta in (-1.1, -.35, .4, 1.3):
                for yaw, pitch in [(0., .18), (.16, .29), (-.14, .12)]:
                    with self.subTest(side=side, theta=theta, yaw=yaw, pitch=pitch):
                        target, points = self.source_lamps(side, theta=theta)
                        feedback = self.feedback(side, yaw, pitch)
                        pixels = self.project(side, points[[1, 3]], feedback)
                        original_pixels = pixels.copy()
                        result = recover_active_motion_target(pixels, self.K, None, side, feedback)
                        self.assertIsNotNone(result)
                        np.testing.assert_allclose(result['target_world_m'], target, atol=1e-9)
                        np.testing.assert_allclose(result['observed_world_m'], points[[1, 3]], atol=1e-9)
                        self.assertEqual(result['observed_world_m'].shape, (2, 3))
                        self.assertEqual(tuple(result['observed_slot_ids']), (1, 3))
                        self.assertLess(result['max_slot_residual_m'], 1e-9)
                        self.assertLess(result['radial_alignment_abs_dot'], 1e-9)
                        self.assertAlmostEqual(result['opposite_distance_m'], .095)
                        self.assertTrue(result['motion_only'])
                        self.assertFalse(result['aim_allowed'])
                        self.assertFalse(result['fire_allowed'])
                        self.assertFalse(result['full_pnp_pose'])
                        self.assertEqual(result['geometry_method'], 'source_plane_active_two_lamp')
                        np.testing.assert_array_equal(pixels, original_pixels)

    def test_active_two_lamps_reversed_order_distortion_and_quaternion(self):
        distortion = np.array([-.08, .02, .001, -.0005, .002])
        for side in ('blue', 'red'):
            target, points = self.source_lamps(side, theta=.85)
            feedback = self.feedback(side, -.12, .28, with_quaternion=True)
            pixels = self.project(side, points[[3, 1]], feedback, distortion)
            result = recover_active_motion_target(pixels, self.K, distortion, side, feedback)
            self.assertIsNotNone(result)
            np.testing.assert_allclose(result['target_world_m'], target, atol=2e-7)
            self.assertEqual(tuple(result['observed_slot_ids']), (3, 1))

    def test_active_tangent_rejects_radial_and_arbitrarily_rotated_pairs(self):
        for side in ('blue', 'red'):
            feedback = self.feedback(side)
            _, radial_points = self.source_lamps(side)
            radial_pixels = self.project(side, radial_points[[0, 2]], feedback)
            self.assertIsNone(recover_active_motion_target(radial_pixels, self.K, None, side, feedback))
            for rotation in (math.radians(20), math.radians(-25), math.radians(45)):
                _, points = self.source_lamps(side, cross_rotation=rotation)
                pixels = self.project(side, points[[1, 3]], feedback)
                self.assertIsNone(recover_active_motion_target(pixels, self.K, None, side, feedback))

    def test_active_pair_rejects_wrong_scale_orbit_and_duplicate_pixels(self):
        feedback = self.feedback('blue')
        for scale, radius in [(.65, .35), (1.35, .35), (1., .20), (1., .42)]:
            _, points = self.source_lamps('blue', lamp_scale=scale, radius=radius)
            pixels = self.project('blue', points[[1, 3]], feedback)
            self.assertIsNone(recover_active_motion_target(pixels, self.K, None, 'blue', feedback))
        _, points = self.source_lamps('blue')
        pixels = self.project('blue', points[[1, 1]], feedback)
        self.assertIsNone(recover_active_motion_target(pixels, self.K, None, 'blue', feedback))

    def test_active_independent_pixel_noise_preserves_metric_center(self):
        rng = np.random.default_rng(231204)
        for side in ('blue', 'red'):
            for theta in (-.9, -.3, .4, 1.1):
                target, points = self.source_lamps(side, theta=theta)
                feedback = self.feedback(side, .09, .24, with_quaternion=side == 'red')
                pixels = self.project(side, points[[1, 3]], feedback)
                pixels += rng.normal(0, .65, pixels.shape)
                result = recover_active_motion_target(pixels, self.K, None, side, feedback)
                self.assertIsNotNone(result)
                self.assertLess(float(np.linalg.norm(result['target_world_m']-target)), .003)
                self.assertLess(result['max_slot_residual_m'], .008)

    def test_active_nan_wrong_count_distortion_and_backward_view_are_rejected(self):
        feedback = self.feedback('blue')
        _, points = self.source_lamps('blue')
        pixels = self.project('blue', points[[1, 3]], feedback)
        for bad in (pixels[:1], np.vstack([pixels, pixels[0]]), points, np.full((2, 2), np.nan)):
            self.assertIsNone(recover_active_motion_target(bad, self.K, None, 'blue', feedback))
        self.assertIsNone(recover_active_motion_target(pixels, self.K, [0, 0, 0], 'blue', feedback))
        self.assertIsNone(recover_active_motion_target(pixels, self.K, [np.nan]*5, 'blue', feedback))
        self.assertIsNone(recover_active_motion_target(pixels, self.K, None, 'blue', dict(yaw=math.pi, pitch=0.)))
        bad_K = self.K.copy();bad_K[1, 1] = np.nan
        with self.assertRaises(ValueError):
            recover_active_motion_target(pixels, bad_K, None, 'blue', feedback)


if __name__ == '__main__':
    unittest.main()
