"""Numerical geometry/model tests; these do not claim a native Gazebo run."""
import math
import unittest

import numpy as np

from energy_aim.simulation_geometry import (
    camera_pose, nominal_camera_matrix, image_points_to_target,
    world_point_to_pixel, solve_ballistic, solve_intercept,
    impact_at_plane, rotate_observed_target, rotor_angle,
    LIGHT_CENTER_RADIUS_M, HIT_RADIUS_M, HIT_SLAB_HALF_M,
)


class SimulationGeometryTests(unittest.TestCase):
    def test_known_zero_geometry_and_camera_to_muzzle(self):
        for team, side in [('blue', -1), ('red', 1)]:
            p = camera_pose(team, 0., 0.)
            np.testing.assert_allclose(p['camera_world_m'], [0, side*2.034, .570], atol=1e-9)
            np.testing.assert_allclose(p['muzzle_world_m'], [0, side*1.975, .495], atol=1e-9)
            np.testing.assert_allclose(p['spawn_world_m'], [0, side*1.950, .495], atol=1e-9)
            camera_to_muzzle = p['R_world_camera'].T @ (p['muzzle_world_m']-p['camera_world_m'])
            np.testing.assert_allclose(camera_to_muzzle, [0., .075, .059], atol=3e-8)

    def test_interface_signs(self):
        blue = camera_pose('blue', .2, .3)['barrel_direction']
        red = camera_pose('red', .2, .3)['barrel_direction']
        self.assertLess(blue[0], 0)
        self.assertGreater(red[0], 0)
        self.assertGreater(blue[2], 0)
        self.assertGreater(red[2], 0)
        np.testing.assert_allclose(blue[:2], -red[:2], atol=1e-12)

    def test_projected_visual_lights_recover_world_center_both_teams(self):
        K = nominal_camera_matrix()
        for team, side in [('blue', -1), ('red', 1)]:
            center = np.array([.18, side*.116, 1.05])
            lights = np.array([center + v for v in [[0, 0, .0475], [.0475, 0, 0],
                                                    [0, 0, -.0475], [-.0475, 0, 0]]])
            lights[:, 1] = side*.128
            pixels = np.array([world_point_to_pixel(p, K, team, .12, .21) for p in lights])
            recovered = image_points_to_target(pixels, K, team, .12, .21)
            np.testing.assert_allclose(recovered, center, atol=1e-10)

    def test_observed_rotation_uses_world_plane_angle(self):
        observed = np.array([.35, -.116, .928])
        rotated = rotate_observed_target(observed, math.pi/2)
        np.testing.assert_allclose(rotated, [0, -.116, 1.278], atol=1e-10)
        self.assertAlmostEqual(rotor_angle(rotated), math.pi/2)

    def test_ballistic_solution_matches_independent_projectile_equation(self):
        for team, side in [('blue', -1), ('red', 1)]:
            for x, z in [(-.3, .65), (.25, 1.25), (.0, .928)]:
                target = np.array([x, side*.116, z])
                result = solve_ballistic(team, target)
                self.assertIsNotNone(result)
                yaw, pitch, flight = result['yaw_rad'], result['pitch_rad'], result['flight_time_s']
                az = yaw+(0 if team == 'blue' else math.pi)
                direction = np.array([-math.sin(az)*math.cos(pitch),
                                      math.cos(az)*math.cos(pitch), math.sin(pitch)])
                spawn = result['spawn_world_m']
                actual = spawn+12*flight*direction+np.array([0., 0., -4.9*flight**2])
                np.testing.assert_allclose(actual, target, atol=1e-10)
                self.assertLess(result['residual_m'], 1e-10)

    def test_intercept_closes_flight_time_and_angular_motion(self):
        observed = np.array([.35, -.116, .928])
        predictor = lambda horizon: rotate_observed_target(observed, -math.pi/3*horizon)
        result = solve_intercept('blue', predictor, delay_s=.035)
        self.assertIsNotNone(result)
        future = predictor(.035+result['flight_time_s'])
        np.testing.assert_allclose(result['target_world_m'], future, atol=1e-6)
        np.testing.assert_allclose(result['impact_world_m'], future, atol=1e-6)

    def test_unreachable_or_unknown_predictions_are_inhibited(self):
        self.assertIsNone(solve_ballistic('blue', [0., -3., 1.]))
        self.assertIsNone(solve_ballistic('blue', [0., -.116, 100.]))
        self.assertIsNone(solve_intercept('blue', lambda _: None))
        with self.assertRaises(ValueError):
            solve_intercept('blue', lambda _: [0, -.116, 1], delay_s=-1)

    def test_plugin_hit_geometry_constants(self):
        self.assertAlmostEqual(HIT_RADIUS_M, .1175)
        self.assertAlmostEqual(HIT_SLAB_HALF_M, .041)
        self.assertAlmostEqual(LIGHT_CENTER_RADIUS_M, .0475)


if __name__ == '__main__':
    unittest.main()
