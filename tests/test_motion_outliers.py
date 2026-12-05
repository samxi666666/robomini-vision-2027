"""Reject corrupt observations without granting old-history fire permission."""
import math
import unittest
import numpy as np
from energy_aim.motion import PhaseTracker
from energy_aim.sim_controller import SimController
from energy_aim import simulation_geometry as sg
from test_sim_controller import render


class MotionOutlierTests(unittest.TestCase):
    def history(self):
        tracker = PhaseTracker()
        for t in np.arange(0., 1.01, .02):
            tracker.update(t, t*math.pi/3)
        self.assertIsNotNone(tracker.predict(.2, 'small'))
        return tracker

    def test_single_impossible_point_is_not_stored_or_used_for_prediction(self):
        tracker = self.history()
        before, resets = list(tracker.samples), tracker.reset_count
        self.assertFalse(tracker.update(1.02, math.pi/3+.3))
        self.assertFalse(tracker.last_update_accepted)
        self.assertEqual(list(tracker.samples), before)
        self.assertEqual(tracker.reset_count, resets)
        self.assertEqual(tracker.rejected_observations, 1)
        self.assertIsNone(tracker.predict(.2, 'small'))
        tracker.update(1.04, 1.04*math.pi/3)
        self.assertTrue(tracker.last_update_accepted)
        self.assertEqual(len(tracker.samples), len(before)+1)
        self.assertIsNotNone(tracker.predict(.2, 'small'))

    def test_repeated_rejections_do_not_extend_last_accepted_timestamp(self):
        tracker = self.history()
        for t in (1.02, 1.04, 1.06):
            tracker.update(t, math.pi/3+.4)
            self.assertFalse(tracker.last_update_accepted)
            self.assertAlmostEqual(tracker.samples[-1][0], 1.)
        tracker.update(1.30, 1.30*math.pi/3)
        self.assertEqual(len(tracker.samples), 1)
        self.assertTrue(tracker.last_update_accepted)
        self.assertIsNone(tracker.predict(.2, 'small'))
        self.assertEqual(tracker.last_reset_reason, 'non-monotonic timestamp or observation gap')

    def test_invalid_clock_and_nonfinite_input_still_clear_old_history(self):
        for stamp, angle in ((.5, .5), (1.02, float('nan'))):
            tracker = self.history()
            tracker.update(stamp, angle)
            self.assertLessEqual(len(tracker.samples), 1)
            self.assertIsNone(tracker.predict(.2, 'small'))

    def test_geometrically_valid_but_impossible_target_holds_controller(self):
        controller = SimController('blue', fire_enabled=False)
        for t in np.arange(0., .81, .02):
            angle = .4+t*math.pi/3
            target = np.array([.35*math.cos(angle), -.116, .928+.35*math.sin(angle)])
            shot = sg.solve_ballistic('blue', target)
            frame, K = render('blue', target, shot['yaw_rad'], shot['pitch_rad'])
            fb = dict(yaw=shot['yaw_rad'], pitch=shot['pitch_rad'], bullet_speed=12., stamp=t)
            controller.step(frame,t,t,K,np.zeros(5),fb,fb,'small')
        self.assertIsNotNone(controller.tracker.predict(.2, 'small'))
        before = list(controller.tracker.samples)
        angle = .4+.8*math.pi/3+.30
        target = np.array([.35*math.cos(angle), -.116, .928+.35*math.sin(angle)])
        shot = sg.solve_ballistic('blue', target)
        frame, K = render('blue',target,shot['yaw_rad'],shot['pitch_rad'])
        fb = dict(yaw=shot['yaw_rad'],pitch=shot['pitch_rad'],bullet_speed=12.,stamp=.82)
        controller.fire_enabled=True
        result=controller.step(frame,.82,.82,K,np.zeros(5),fb,fb,'small')
        self.assertFalse(result.fire)
        self.assertEqual(result.reason,'motion observation rejected')
        self.assertEqual((result.yaw,result.pitch),(fb['yaw'],fb['pitch']))
        self.assertEqual(list(controller.tracker.samples),before)
        self.assertEqual(controller.stable,0)


if __name__ == '__main__':
    unittest.main()
