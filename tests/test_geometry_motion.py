import math
import unittest

import cv2
import numpy as np

from energy_aim.geometry import estimate_pose, aim_angles
from energy_aim.motion import PhaseTracker


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[900., 0, 640], [0, 910., 360], [0, 0, 1]])
        self.obj = np.array([[0, -.04, 0], [.04, 0, 0], [0, .04, 0], [-.04, 0, 0]], np.float64)

    def test_pnp_metric_translation_with_tilt_and_distortion(self):
        truth = np.array([.18, -.09, 1.9])
        dist = np.array([-.10, .02, .001, -.002, 0.])
        image, _ = cv2.projectPoints(self.obj, np.array([.25, -.18, .6]), truth, self.K, dist)
        pose = estimate_pose(image.reshape(4, 2), self.K, dist, .04)
        self.assertIsNotNone(pose)
        np.testing.assert_allclose(pose.tvec, truth, atol=1e-5)
        self.assertLess(pose.reprojection_error, 1e-5)

    def test_cross_cyclic_symmetry_preserves_center_translation(self):
        truth = np.array([-.2, .05, 2.1])
        image, _ = cv2.projectPoints(self.obj, np.array([.2, .1, .6]), truth, self.K, np.zeros(5))
        for offset in range(4):
            pose = estimate_pose(np.roll(image.reshape(4, 2), offset, axis=0), self.K, arm_radius_m=.04)
            self.assertIsNotNone(pose)
            np.testing.assert_allclose(pose.tvec, truth, atol=1e-5)

    def test_bad_observation_is_rejected(self):
        self.assertIsNone(estimate_pose([[1, 1]]*4, self.K, arm_radius_m=.04))
        self.assertIsNone(estimate_pose([[1, 2]], self.K, arm_radius_m=.04))
        with self.assertRaises(ValueError):
            estimate_pose(np.zeros((4, 2)), np.eye(3), arm_radius_m=0)
        with self.assertRaises(ValueError):
            estimate_pose(np.zeros((4, 2)), np.zeros((3, 3)), arm_radius_m=.04)

    def test_custom_measurement_points(self):
        obj = self.obj.copy()
        obj[0, 1] -= .005
        image, _ = cv2.projectPoints(obj, np.array([.1, .2, .3]), np.array([.1, 0, 2.]), self.K, np.zeros(5))
        pose = estimate_pose(image.reshape(4, 2), self.K, object_points_m=obj)
        np.testing.assert_allclose(pose.tvec, [.1, 0, 2], atol=1e-5)

    def test_aim_sign_and_current_joint_increments(self):
        a = aim_angles([.2, -.1, 2.], current_yaw_deg=-3., current_pitch_deg=1.)
        self.assertLess(a['yaw_deg'], 0)  # camera right means base right / negative yaw
        self.assertGreater(a['pitch_deg'], 0)
        self.assertAlmostEqual(a['delta_yaw_deg'], a['yaw_deg']+3.)
        self.assertAlmostEqual(a['delta_pitch_deg'], a['pitch_deg']-1.)
        np.testing.assert_allclose(a['target_base_m'], [2., -.2, .1])

    def test_nonzero_camera_offset_and_yaw_wrap(self):
        a = aim_angles([0, 0, 2], t_base_camera=[0, .1, .2])
        self.assertGreater(a['yaw_deg'], 0)
        self.assertGreater(a['pitch_deg'], 0)
        a = aim_angles([-.01, 0, -2], current_yaw_deg=-179.)
        self.assertLess(abs(a['delta_yaw_deg']), 3.)
        with self.assertRaises(ValueError):
            aim_angles([0, 0, 0])
        with self.assertRaises(ValueError):
            aim_angles([0, 0, 2], R_base_camera=np.eye(3)*2)


class MotionTests(unittest.TestCase):
    def test_small_wrap_and_multiple_target_switches(self):
        tracker = PhaseTracker()
        for i, t in enumerate(np.arange(0, 2., .02)):
            angle = 2.9 + math.pi/3*t + (i//17)*2*math.pi/5
            tracker.update(t, math.atan2(math.sin(angle), math.cos(angle)))
        prediction = tracker.predict(.2, "small")
        self.assertIsNotNone(prediction)
        self.assertAlmostEqual(prediction['delta_rad'], math.pi/3*.2, places=8)
        self.assertLess(prediction['residual_rad'], 1e-10)

    def test_clockwise_motion(self):
        tracker = PhaseTracker()
        for t in np.arange(0, 1., .02):
            tracker.update(t, -.3-math.pi/3*t)
        self.assertAlmostEqual(tracker.predict(.1)['delta_rad'], -math.pi/30)

    def test_gap_jump_and_insufficient_history_inhibit_prediction(self):
        tracker = PhaseTracker()
        self.assertIsNone(tracker.predict(.2))
        for t in np.arange(0, .5, .02):
            tracker.update(t, math.pi/3*t)
        tracker.update(1., 1.)
        self.assertEqual(len(tracker.samples), 1)
        self.assertIsNone(tracker.predict(.1))
        tracker.update(1.01, 1.3)
        self.assertEqual(len(tracker.samples), 1)
        self.assertIsNone(tracker.predict(.1))

    def test_stationary_observation_is_not_small_rotor(self):
        tracker = PhaseTracker()
        for t in np.arange(0, 1., .02):
            tracker.update(t, .5)
        self.assertIsNone(tracker.predict(.1))

    def test_big_model_both_directions_with_switches(self):
        # Test generated observations only; estimator never receives the parameters.
        for direction in [-1, 1]:
            a, w, phi = .913, 1.947, .71
            tracker = PhaseTracker()
            ts = np.arange(0., 5., .025)
            def theta(t):
                return direction*((2.090-a)*t+a/w*(math.cos(phi)-math.cos(w*t+phi)))
            for i, t in enumerate(ts):
                switched = theta(t)+(i//29)*2*math.pi/5
                tracker.update(t, math.atan2(math.sin(switched), math.cos(switched)))
            p = tracker.predict(.24, "big")
            self.assertIsNotNone(p)
            self.assertLess(abs(p['delta_rad']-(theta(ts[-1]+.24)-theta(ts[-1]))), .002)
            self.assertLess(p['residual_rad'], .001)
            self.assertGreaterEqual(p['a'], .780)
            self.assertLessEqual(p['a'], 1.045)

    def test_invalid_horizon_and_sampling_bound(self):
        with self.assertRaises(ValueError):
            PhaseTracker(max_gap_s=1.)
        tracker = PhaseTracker()
        with self.assertRaises(ValueError):
            tracker.predict(-.1)
        with self.assertRaises(ValueError):
            tracker.predict(.1, 'unknown')


if __name__ == '__main__':
    unittest.main()
