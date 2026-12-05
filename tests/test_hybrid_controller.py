"""ROI-to-controller behavior on source-geometry projections, not YOLO inference.

The proposal callback is a fixed fixture box. Neither inference accuracy nor a
native Gazebo closed loop is claimed by these tests. Original camera intrinsics
must remain paired with the restored full-frame lamp coordinates.
"""
import math
import unittest
from unittest.mock import patch
import numpy as np

from energy_aim.detector import Detection
from energy_aim.hybrid_detector import HybridDetector, Proposal
from energy_aim.sim_controller import SimController
from energy_aim import simulation_geometry as sg
from test_sim_controller import render


def fixture(side):
    target = np.array([.35 * math.cos(.4), -.116 if side == 'blue' else .116,
                       .928 + .35 * math.sin(.4)])
    shot = sg.solve_ballistic(side, target)
    frame, K = render(side, target, shot['yaw_rad'], shot['pitch_rad'])
    feedback = dict(yaw=shot['yaw_rad'], pitch=shot['pitch_rad'],
                    bullet_speed=12., stamp=0.)
    # Box the complete isolated fixture plate, using only this rendered image.
    # This is an injected fixed test proposal, not a learned detector.
    ys, xs = np.nonzero(np.max(frame, axis=2))
    box = (float(xs.min() - 24), float(ys.min() - 24),
           float(xs.max() + 25), float(ys.max() + 25))
    return target, frame, K, feedback, box


class HybridControllerTests(unittest.TestCase):
    def step(self, controller, frame, K, feedback, i):
        stamp = i / 60
        feedback['stamp'] = stamp
        return controller.step(frame, stamp, stamp, K, np.zeros(5), feedback, feedback, 'fixed')

    def test_restored_coordinates_keep_original_K_and_three_frame_gate(self):
        for side in ['blue', 'red']:
            with self.subTest(side=side):
                target, frame, K, feedback, box = fixture(side)
                original_K = K.copy()
                hybrid = HybridDetector(side, proposal_provider=lambda f: [
                    Proposal(box, .31, 'rune_plate')])
                controller = SimController(side, fire_enabled=True, detector=hybrid)
                self.assertIs(controller.detector, hybrid)
                for i in range(3):
                    result = self.step(controller, frame, K, feedback, i)
                    self.assertEqual(result.fire, i == 2)
                    self.assertIsNotNone(result.pose)
                    self.assertLess(float(np.linalg.norm(result.target_world - target)), .003)
                    self.assertLess(abs(result.yaw - feedback['yaw']), .003)
                    self.assertLess(abs(result.pitch - feedback['pitch']), .003)
                np.testing.assert_array_equal(K, original_K)
                self.assertGreater(hybrid.last_rois[0][0], 300)
                # A low proposal score is not copied into geometry confidence.
                self.assertGreater(result.detections[0].confidence, .8)

    def test_missing_roi_revokes_stability_and_requires_three_new_frames(self):
        _, frame, K, feedback, box = fixture('blue')
        enabled = [True]
        hybrid = HybridDetector(proposal_provider=lambda f: [
            Proposal(box, .99, 'rune_plate')] if enabled[0] else [])
        controller = SimController('blue', fire_enabled=True, detector=hybrid)
        for i in range(2):
            self.assertFalse(self.step(controller, frame, K, feedback, i).fire)
        enabled[0] = False
        lost = self.step(controller, frame, K, feedback, 2)
        self.assertFalse(lost.fire)
        self.assertIsNone(lost.target_world)
        self.assertEqual(controller.stable, 0)
        enabled[0] = True
        for i in range(3, 6):
            self.assertEqual(self.step(controller, frame, K, feedback, i).fire, i == 5)

    def test_crop_truncation_cannot_authorize_fire(self):
        _, frame, K, feedback, box = fixture('blue')
        proposals = [Proposal(box, .99, 'rune_plate')]
        hybrid = HybridDetector(proposal_provider=lambda f: proposals, padding=0.)
        controller = SimController('blue', fire_enabled=True, detector=hybrid)
        for i in range(2):
            self.assertFalse(self.step(controller, frame, K, feedback, i).fire)
        center = controller.last_point
        self.assertIsNotNone(center)
        # Crop to a thin strip through the lamp pattern; full plate support is
        # absent even though the proposal confidence is almost one.
        geometry = hybrid.detect(frame)[0]
        cx, cy = geometry.center
        proposals[:] = [Proposal((cx - 55, cy - 6, cx + 55, cy + 6), .999, 'rune_plate')]
        for i in range(2, 6):
            result = self.step(controller, frame, K, feedback, i)
            self.assertFalse(result.fire)
            self.assertIsNone(result.target_world)
            self.assertEqual(controller.stable, 0)

    def test_high_yolo_score_cannot_replace_low_geometry_quality(self):
        _, frame, K, feedback, box = fixture('blue')
        hybrid = HybridDetector(proposal_provider=lambda f: [
            Proposal(box, .999, 'rune_plate')])
        original_detect = hybrid.refiner.detect
        def low_quality(roi):
            return [Detection(d.state, d.center, d.light_centers, .40)
                    for d in original_detect(roi)]
        controller = SimController('blue', fire_enabled=True, detector=hybrid)
        with patch.object(hybrid.refiner, 'detect', side_effect=low_quality):
            for i in range(5):
                result = self.step(controller, frame, K, feedback, i)
                self.assertFalse(result.fire)
                self.assertIsNone(result.target_world)
                self.assertEqual(len(result.detections), 1)
                self.assertEqual(result.detections[0].confidence, .40)
                self.assertEqual(controller.stable, 0)

    def test_high_quality_off_orbit_cross_resets_stability_and_never_fires(self):
        for side in ['blue', 'red']:
            with self.subTest(side=side):
                _, frame, K, feedback, box = fixture(side)
                proposals = [Proposal(box, .99, 'rune_plate')]
                hybrid = HybridDetector(side, proposal_provider=lambda f: proposals)
                controller = SimController(side, fire_enabled=True, detector=hybrid)
                for i in range(2):
                    self.assertFalse(self.step(controller, frame, K, feedback, i).fire)
                self.assertEqual(controller.stable, 2)

                # Render a real four-lamp pattern on the source plane, but at
                # radius 120 mm rather than the source rotor's 350 mm orbit.
                # Both the proposal and CV geometry are deliberately strong.
                distractor = np.array([.12 * math.cos(.4),
                                       -.116 if side == 'blue' else .116,
                                       .928 + .12 * math.sin(.4)])
                shot = sg.solve_ballistic(side, distractor)
                wrong_frame, wrong_K = render(side, distractor, shot['yaw_rad'], shot['pitch_rad'])
                ys, xs = np.nonzero(np.max(wrong_frame, axis=2))
                wrong_box = (float(xs.min() - 24), float(ys.min() - 24),
                             float(xs.max() + 25), float(ys.max() + 25))
                proposals[:] = [Proposal(wrong_box, .999, 'rune_plate')]
                wrong_feedback = dict(yaw=shot['yaw_rad'], pitch=shot['pitch_rad'],
                                      bullet_speed=12., stamp=0.)
                for i in range(2, 8):
                    result = self.step(controller, wrong_frame, wrong_K, wrong_feedback, i)
                    self.assertEqual(len(result.detections), 1)
                    self.assertGreater(result.detections[0].confidence, .8)
                    self.assertIsNotNone(result.pose)
                    self.assertEqual(result.reason, 'target outside source-scene orbit prior')
                    self.assertFalse(result.fire)
                    self.assertIsNone(result.target_world)
                    self.assertEqual(controller.stable, 0)
                    self.assertIsNone(controller.last_point)
                    self.assertEqual(result.yaw, wrong_feedback['yaw'])
                    self.assertEqual(result.pitch, wrong_feedback['pitch'])


if __name__ == '__main__':
    unittest.main()
