"""Capture-feedback pairing tests; numeric fixtures are not native hit evidence."""
import copy
import math
import unittest

import numpy as np

from energy_aim.feedback_sync import interpolate_capture_feedback, select_capture_feedback
from energy_aim import simulation_geometry as sg


def feedback(stamp, yaw=0., pitch=.22, side='blue', value_time=None, joint_yaw=None):
    a = yaw+(0. if side == 'blue' else math.pi)
    c1, s1, c2, s2 = math.cos(a/2), math.sin(a/2), math.cos(pitch/2), math.sin(pitch/2)
    return dict(stamp=stamp, yaw=yaw if joint_yaw is None else joint_yaw, pitch=pitch,
                q=[c1*c2, c1*s2, s1*s2, s1*c2], bullet_speed=12., bullet_count=1)


def pose_benchmark(period=.01, receipt_delay_s=0., side='blue', omega=.3):
    """Static world target, moving camera, known timing fixture; no live truth.

    Fresh q is published at period, while joint yaw is held at20Hz. Camera pose
    must use q. Delay shifts only feedback stamps and deliberately demonstrates
    that interpolation cannot infer/cancel an unknown receipt-time bias.
    """
    sign = -1. if side == 'blue' else 1.
    theta = 1.0
    center = np.array([.35*math.cos(theta), sign*.116, .928+.35*math.sin(theta)])
    lights = np.array([center+np.array([.0475*math.cos(theta+j*math.pi/2), 0.,
                                       .0475*math.sin(theta+j*math.pi/2)]) for j in range(4)])
    lights[:, 1] = sign*.128
    K = sg.nominal_camera_matrix()
    samples = []
    for t in np.arange(0., 2.051, period):
        held_t = math.floor((float(t)+1e-10)/.05)*.05
        samples.append(feedback(float(t)+receipt_delay_s, omega*(float(t)-1.), side=side,
                                joint_yaw=omega*(held_t-1.)))
    errors = dict(nearest=[], interpolated=[])
    phase_errors = dict(nearest=[], interpolated=[])
    gaps = []
    for t in np.arange(.103, 1.95, 1/60):
        actual = feedback(float(t), omega*(float(t)-1.), side=side)
        pixels = np.array([sg.world_point_to_pixel(p, K, side, actual['yaw'], actual['pitch'], actual['q'])
                           for p in lights])
        nearest = min(samples, key=lambda row: abs(row['stamp']-t))
        paired = interpolate_capture_feedback(samples, t)
        if paired is None:
            raise AssertionError('Fixture should have a bounded bracket')
        gaps.append(paired['_sync']['bracket_span_s'])
        for key, fb in [('nearest', nearest), ('interpolated', paired)]:
            recovered = sg.image_points_to_target(pixels, K, side, fb['yaw'], fb['pitch'], fb['q'])
            errors[key].append(float(np.linalg.norm(recovered-center)))
            angle = math.atan2(recovered[2]-.928, recovered[0])
            phase_errors[key].append(abs(math.atan2(math.sin(angle-theta), math.cos(angle-theta))))
    return dict(fixture='synthetic static-target camera-slew timing test, NOT live V4 replay',
                feedback_period_s=period, injected_receipt_delay_s=receipt_delay_s, omega_rad_s=omega,
                q_is_used_independently_of_20hz_held_joint_angles=True,
                bracket_span_s_max=float(max(gaps)), frames=len(errors['nearest']),
                error_m={key:dict(rms=float(np.sqrt(np.mean(np.square(values)))),
                                  p95=float(np.percentile(values,95)), maximum=float(max(values)))
                         for key, values in errors.items()},
                phase_error_rad={key:dict(rms=float(np.sqrt(np.mean(np.square(values)))),
                                          p95=float(np.percentile(values,95)))
                                 for key, values in phase_errors.items()})


class FeedbackSyncTests(unittest.TestCase):
    def test_bracket_slerp_preserves_discrete_fields_and_inputs(self):
        left, right = feedback(1., -.1), feedback(1.05, -.08)
        right['bullet_count'] = 2
        raw = [left, right];before = copy.deepcopy(raw)
        result = interpolate_capture_feedback(raw, 1.025)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result['yaw'], -.09)
        self.assertEqual(result['bullet_count'], 1)
        self.assertEqual(result['stamp'], 1.025)
        self.assertEqual(result['_sync']['method'], 'interpolated_slerp')
        self.assertAlmostEqual(result['_sync']['bracket_span_s'], .05)
        self.assertAlmostEqual(result['_sync']['nearest_age_s'], .025)
        self.assertFalse(result['_sync']['source_sensor_age_known'])
        self.assertEqual(raw, before)
        result['q'][0] = 0.
        self.assertEqual(raw, before)

    def test_no_interpolation_extrapolation_and_explicit_nearest_fallback(self):
        raw = [feedback(0.), feedback(.02)]
        self.assertIsNone(interpolate_capture_feedback(raw, -.01))
        self.assertIsNone(interpolate_capture_feedback(raw, .04))
        nearest = select_capture_feedback(raw, .04)
        self.assertEqual(nearest['_sync']['method'], 'nearest')
        self.assertEqual(nearest['stamp'], .02)
        self.assertAlmostEqual(nearest['_sync']['nearest_age_s'], .02)
        self.assertIsNone(select_capture_feedback(raw, .30))

    def test_large_gap_and_pose_jump_never_called_interpolated(self):
        raw = [feedback(0., 0.), feedback(.20, .04)]
        self.assertIsNone(interpolate_capture_feedback(raw, .10))
        selected = select_capture_feedback(raw, .10)
        self.assertEqual(selected['_sync']['method'], 'nearest')
        self.assertAlmostEqual(selected['_sync']['bracket_span_s'], .20)
        self.assertIsNone(interpolate_capture_feedback([feedback(0., 0.), feedback(.02, 1.)], .01))

    def test_quaternion_sign_and_yaw_wrap_are_short_arc(self):
        left = feedback(0., math.radians(179))
        right = feedback(.02, math.radians(-179))
        right['q'] = [-v for v in right['q']]
        result = interpolate_capture_feedback([left, right], .01)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(abs(result['yaw']), math.pi)
        rotation = sg.quaternion_rotation(result['q'])
        np.testing.assert_allclose(rotation, sg.quaternion_rotation(feedback(.01, math.pi)['q']), atol=1e-9)
        self.assertLess(result['_sync']['quaternion_angle_rad'], .04)

    def test_duplicate_receive_timestamps_use_last_and_clock_reset_rejects(self):
        old, latest = feedback(.02, .01), feedback(.02, .02)
        result = select_capture_feedback([feedback(0.), old, latest], .02)
        self.assertEqual(result['_sync']['method'], 'exact')
        self.assertAlmostEqual(result['yaw'], .02)
        self.assertEqual(result['_sync']['duplicates_collapsed'], 1)
        self.assertIsNone(select_capture_feedback([feedback(1.), feedback(.02)], .02))

    def test_fresh_q_is_not_rebuilt_from_held_joint_angles(self):
        raw = [feedback(.02, .006, joint_yaw=0.), feedback(.03, .009, joint_yaw=0.)]
        result = interpolate_capture_feedback(raw, .025)
        self.assertEqual(result['yaw'], 0.)
        rotation = sg.quaternion_rotation(result['q'])
        expected = sg.quaternion_rotation(feedback(.025, .0075)['q'])
        np.testing.assert_allclose(rotation, expected, atol=1e-9)

    def test_malformed_values_and_missing_q_pair(self):
        bad = feedback(.02);bad['q'] = [0.,0.,0.,0.]
        self.assertIsNone(interpolate_capture_feedback([feedback(0.), bad], .01))
        bad = feedback(.02);bad['q'] = [float('nan'),0.,0.,1.]
        self.assertIsNone(interpolate_capture_feedback([feedback(0.), bad], .01))
        no_q = feedback(.02);no_q.pop('q')
        self.assertIsNone(interpolate_capture_feedback([feedback(0.), no_q], .01))
        left = feedback(0.);left.pop('q')
        both_angles = interpolate_capture_feedback([left, no_q], .01)
        self.assertEqual(both_angles['_sync']['method'], 'interpolated_angles')
        self.assertIsNone(select_capture_feedback([dict(stamp=float('nan'))], 0.))

    def test_ideal_100hz_q_fixture_reduces_plane_reconstruction_jitter(self):
        for side in ('blue', 'red'):
            stats = pose_benchmark(.01, side=side)
            self.assertGreater(stats['error_m']['nearest']['p95'], .001)
            self.assertLess(stats['error_m']['interpolated']['maximum'], 1e-6)
            self.assertLessEqual(stats['bracket_span_s_max'], .010000001)

    def test_common_receipt_time_bias_is_not_fixed_by_interpolation(self):
        stats = pose_benchmark(.01, receipt_delay_s=.02)
        self.assertGreater(stats['error_m']['interpolated']['p95'], .008)


if __name__ == '__main__':
    unittest.main()
