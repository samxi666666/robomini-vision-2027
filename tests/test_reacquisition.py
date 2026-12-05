"""Visual rejection must release a stuck view; stale state must not start search.

Fixtures are image projections of pinned scene geometry, not native Gazebo
completion evidence. These tests exercise controller decisions before querying
search eligibility, rather than duplicating the helper's reason allowlist.
"""
import math
import unittest
import cv2
import numpy as np

from energy_aim.hybrid_detector import HybridDetector, Proposal
from energy_aim.sim_controller import SimController, needs_visual_reacquisition
from energy_aim import simulation_geometry as sg
from test_sim_controller import render


def scene(side, radius=.35, partial=False):
    target = np.array([radius * math.cos(.4), -.116 if side == 'blue' else .116,
                       .928 + radius * math.sin(.4)])
    shot = sg.solve_ballistic(side, target)
    frame, K = render(side, target, shot['yaw_rad'], shot['pitch_rad'])
    feedback = dict(yaw=shot['yaw_rad'], pitch=shot['pitch_rad'], bullet_speed=12., stamp=0.)
    ys, xs = np.nonzero(np.max(frame, axis=2))
    box = (float(xs.min() - 24), float(ys.min() - 24),
           float(xs.max() + 25), float(ys.max() + 25))
    if partial:
        mask = (np.max(frame, axis=2) > 100).astype(np.uint8)
        count, labels = cv2.connectedComponents(mask, connectivity=8)
        if count != 5:
            raise AssertionError('Rendered fixture must start with four separated lamps')
        frame[labels == 1] = 0
    return target, frame, K, feedback, box


def decide(controller, frame, K, feedback, index=0, mode='fixed', now=None):
    stamp = index / 60
    feedback['stamp'] = stamp
    return controller.step(frame, stamp, stamp if now is None else now,
                           K, np.zeros(5), feedback, feedback, mode)


class ReacquisitionTests(unittest.TestCase):
    def test_visible_strong_off_orbit_cross_does_not_permanently_block_search(self):
        for side in ['blue', 'red']:
            with self.subTest(side=side):
                _, frame, K, feedback, _ = scene(side, radius=.12)
                controller = SimController(side, fire_enabled=True)
                for i in range(6):
                    result = decide(controller, frame, K, feedback, i)
                    self.assertEqual(len(result.detections), 1)
                    self.assertGreater(result.detections[0].confidence, .8)
                    self.assertIsNotNone(result.pose)
                    self.assertIsNone(result.target_world)
                    self.assertFalse(result.fire)
                    self.assertTrue(needs_visual_reacquisition(result))

    def test_on_orbit_target_tracks_or_collects_motion_without_blind_search(self):
        for side in ['blue', 'red']:
            for mode in ['fixed', 'big']:
                with self.subTest(side=side, mode=mode):
                    target, frame, K, feedback, _ = scene(side)
                    controller = SimController(side, fire_enabled=True)
                    for i in range(3):
                        result = decide(controller, frame, K, feedback, i, mode=mode)
                        self.assertIsNotNone(result.target_world)
                        self.assertLess(float(np.linalg.norm(result.target_world - target)), .003)
                        self.assertFalse(needs_visual_reacquisition(result))
                    if mode == 'big':
                        self.assertFalse(result.fire)
                        self.assertIn('history', result.reason)

    def test_stale_state_and_unknown_mode_do_not_authorize_search(self):
        # Use an off-orbit image that otherwise genuinely requests recovery:
        # stale timing must take priority over the visible distractor.
        _, frame, K, feedback, _ = scene('blue', radius=.12)
        controller = SimController('blue', fire_enabled=True)
        result = decide(controller, frame, K, feedback, now=1.)
        self.assertIsNone(result.target_world)
        self.assertFalse(result.fire)
        self.assertIn('stale', result.reason)
        self.assertFalse(needs_visual_reacquisition(result))
        result = decide(controller, frame, K, feedback, mode='not-a-known-mode')
        self.assertIsNone(result.target_world)
        self.assertFalse(result.fire)
        self.assertFalse(needs_visual_reacquisition(result))

    def test_rejected_three_lamp_geometry_also_releases_search(self):
        for side in ['blue', 'red']:
            with self.subTest(side=side):
                _, frame, K, feedback, box = scene(side, radius=.12, partial=True)
                detector = HybridDetector(side, proposal_provider=lambda f: [Proposal(box, .99, 'rune_plate')])
                controller = SimController(side, fire_enabled=True, detector=detector)
                for i in range(4):
                    result = decide(controller, frame, K, feedback, i)
                    self.assertEqual([d.state for d in result.detections], ['partial_pending'])
                    self.assertEqual(result.detections[0].light_centers.shape, (3, 2))
                    self.assertGreaterEqual(result.detections[0].confidence, .86)
                    self.assertIn('partial', result.reason)
                    self.assertIsNone(result.target_world)
                    self.assertFalse(result.fire)
                    self.assertTrue(needs_visual_reacquisition(result))

    def test_valid_three_lamp_confirmation_does_not_trigger_search(self):
        target, frame, K, feedback, box = scene('blue', partial=True)
        detector = HybridDetector(proposal_provider=lambda f: [Proposal(box, .99, 'rune_plate')])
        controller = SimController('blue', fire_enabled=True, detector=detector)
        for i in range(3):
            result = decide(controller, frame, K, feedback, i)
            self.assertEqual(result.geometry_method, 'source_plane_three_lamp')
            self.assertIsNotNone(result.target_world)
            self.assertLess(float(np.linalg.norm(result.target_world - target)), .003)
            self.assertFalse(result.fire)
            self.assertIn('confirming', result.reason)
            self.assertFalse(needs_visual_reacquisition(result))


if __name__ == '__main__':
    unittest.main()
