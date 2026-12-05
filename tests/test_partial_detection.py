"""Three real lamp observations, with no fabricated fourth/PnP correspondence.

These are geometry/ROI regression tests, not semantic plate recognition or proof
of firing accuracy. A partial candidate still needs source-plane and temporal
verification by its consumer. No task weights, datasets, or scenes are changed.
"""
import math
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import cv2
import numpy as np

from energy_aim.detector import Detection, Detector
from energy_aim.geometry import estimate_pose
from energy_aim.hybrid_detector import HybridDetector, Proposal
from energy_aim.partial_detection import detect_partial_pending
from test_official_visuals import projected_target


def bar(frame, center, angle, length=15., width=5., color=(255, 0, 0)):
    corners = cv2.boxPoints((tuple(map(float, center)), (length, width), math.degrees(angle)))
    cv2.fillConvexPoly(frame, np.rint(corners).astype(np.int32), color)


def cross(frame, center, missing=None, angle=0., color=(255, 0, 0)):
    for j in range(4):
        if j == missing:
            continue
        a = angle + j * math.pi / 2
        point = np.array(center) + 26 * np.array([math.cos(a), math.sin(a)])
        bar(frame, point, a, color=color)
    return frame


def erase_component(frame, missing, color):
    """Cover exactly one complete separated lamp, preserving other real pixels."""
    image = frame.copy()
    channel = 0 if color == 'blue' else 2
    other = 2 if color == 'blue' else 0
    mask = ((image[:, :, channel] > 160) & (image[:, :, other] < 60)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count != 5:
        raise AssertionError(f'Fixture needs four separated lamps, got {count - 1}')
    image[labels == missing + 1] = (35, 35, 35)
    observed = []
    for label in range(1, count):
        if label == missing + 1:
            continue
        contours, _ = cv2.findContours((labels == label).astype(np.uint8), cv2.RETR_EXTERNAL,
                                      cv2.CHAIN_APPROX_SIMPLE)
        observed.append(cv2.minAreaRect(contours[0])[0])
    return image, np.array(observed)


class PartialDetectionTests(unittest.TestCase):
    def test_each_missing_arm_and_rotation_keeps_exactly_three_real_points(self):
        for missing in range(4):
            for angle in [0., .2, .78, 1.1]:
                with self.subTest(missing=missing, angle=angle):
                    frame = cross(np.zeros((320, 480, 3), np.uint8), (235, 160), missing, angle)
                    detector = Detector()
                    existing = detector.detect(frame)
                    found = detect_partial_pending(frame, detector, existing)
                    self.assertEqual(len(found), 1)
                    result = found[0]
                    self.assertEqual(result.state, 'partial_pending')
                    self.assertEqual(result.light_centers.shape, (3, 2))
                    self.assertLess(float(np.linalg.norm(result.center - [235, 160])), 1.5)
                    self.assertGreaterEqual(result.confidence, .86)
                    self.assertLessEqual(result.confidence, .95)
                    # Every reported observation is inside an actually lit bar.
                    for x, y in np.rint(result.light_centers).astype(int):
                        self.assertGreater(frame[y, x, 0], 200)
                    # Ordinary four-point PnP must reject these three points.
                    K = np.array([[900., 0, 240], [0, 900., 160], [0, 0, 1]])
                    self.assertIsNone(estimate_pose(result.light_centers, K, np.zeros(5), .0475))

    def test_projected_official_geometry_with_moderate_tilt_and_each_occluded_lamp(self):
        for color in ['blue', 'red']:
            for tilt in [15., 30.]:
                for roll in [0., 22.5, 45., 72.]:
                    for missing in range(4):
                        with self.subTest(color=color, tilt=tilt, roll=roll, missing=missing):
                            full, expected = projected_target(tilt, roll, color=color)
                            frame, observed = erase_component(full, missing, color)
                            detector = Detector(color)
                            found = detect_partial_pending(frame, detector, detector.detect(frame))
                            self.assertEqual(len(found), 1)
                            result = found[0]
                            self.assertLess(float(np.linalg.norm(result.center - expected)), 2.)
                            self.assertEqual(result.light_centers.shape, (3, 2))
                            distances = np.linalg.norm(result.light_centers[:, None] - observed[None], axis=2)
                            self.assertLess(float(np.max(np.min(distances, axis=1))), .02)

    def test_normal_two_and_four_lamps_never_add_partial(self):
        for state in ['pending', 'activated']:
            for roll in [0., 22.5, 72.]:
                with self.subTest(state=state, roll=roll):
                    frame, _ = projected_target(15., roll, state=state)
                    detector = Detector()
                    existing = detector.detect(frame)
                    self.assertEqual(len(existing), 1)
                    self.assertEqual(existing[0].state, state)
                    self.assertEqual(detect_partial_pending(frame, detector, existing), [])
                    # Four lamps must also reject arbitrary three-arm subsets
                    # even if the caller has no prior full-pattern result.
                    self.assertEqual(detect_partial_pending(frame, detector), [])

    def test_observed_bar_cut_at_roi_boundary_is_rejected(self):
        frame = cross(np.zeros((220, 220, 3), np.uint8), (100, 100), missing=1)
        # The top lamp is partially cut while the opposite pair remains visible.
        roi = frame[68:170, 30:170]
        detector = Detector()
        self.assertEqual(detect_partial_pending(roi, detector, detector.detect(roi)), [])

    def test_crop_removing_a_whole_arm_is_not_an_occlusion_witness(self):
        frame = cross(np.zeros((260, 360, 3), np.uint8), (180, 120))
        # This narrow ROI removes the upper lamp but leaves three complete
        # observed components; Hybrid's complete-footprint gate must abstain.
        hybrid = HybridDetector(proposal_provider=lambda f: [
            Proposal((130, 114, 231, 175), .99, 'rune_plate')], padding=0.)
        self.assertEqual(hybrid.detect(frame), [])

    def test_nonradial_unequal_radius_and_inconsistent_three_bars_rejected(self):
        cases = [
            [((-26, 0), 0., 15., 5.), ((26, 0), 0., 15., 5.), ((0, -26), 0., 15., 5.)],
            [((-26, 0), 0., 15., 5.), ((26, 0), 0., 15., 5.), ((0, -60), math.pi/2, 15., 5.)],
            [((-26, 0), 0., 15., 5.), ((45, 0), 0., 15., 5.), ((0, -26), math.pi/2, 15., 5.)],
            [((-26, 0), 0., 15., 5.), ((26, 0), 0., 15., 5.), ((0, -26), math.pi/2, 7., 2.)],
        ]
        for index, configuration in enumerate(cases):
            with self.subTest(case=index):
                frame = np.zeros((320, 480, 3), np.uint8)
                for offset, angle, length, width in configuration:
                    bar(frame, np.array([235, 160]) + offset, angle, length, width)
                detector = Detector()
                self.assertEqual(detect_partial_pending(frame, detector, detector.detect(frame)), [])

    def test_far_existing_clutter_pair_does_not_hide_a_local_three_lamp_pattern(self):
        frame = cross(np.zeros((320, 480, 3), np.uint8), (235, 160), missing=1)
        ghost = Detection('activated', np.array([280., 120.]),
                          np.array([[209., 160.], [351., 80.]]), .84)
        found = detect_partial_pending(frame, Detector(), [ghost])
        self.assertEqual(len(found), 1)
        self.assertLess(float(np.linalg.norm(found[0].center - [235, 160])), 1.)

    def test_hybrid_partial_restores_full_frame_coordinates_without_filling_fourth(self):
        frame = cross(np.zeros((360, 640, 3), np.uint8), (340, 220), missing=2, angle=.2)
        detector = Detector()
        direct = detect_partial_pending(frame, detector, detector.detect(frame))[0]
        hybrid = HybridDetector(proposal_provider=lambda f: [
            Proposal((285, 165, 395, 275), .31, 'rune_plate')])
        found = hybrid.detect(frame)
        self.assertEqual([d.state for d in found], ['partial_pending'])
        self.assertEqual(found[0].light_centers.shape, (3, 2))
        np.testing.assert_allclose(found[0].center, direct.center, atol=.01)
        np.testing.assert_allclose(found[0].light_centers, direct.light_centers, atol=.01)
        self.assertGreater(found[0].confidence, .86)
        self.assertAlmostEqual(found[0].confidence, direct.confidence, places=4)
        self.assertEqual(hybrid.last_rois, [(263, 143, 417, 297)])

    def test_centered_coherent_two_and_four_lamp_rois_skip_partial_combinations(self):
        for state in ['pending', 'activated']:
            with self.subTest(state=state):
                frame, center = projected_target(15., 22.5, state=state)
                x, y = center
                box = (x - 55, y - 55, x + 55, y + 55)
                baseline = Detector().detect(frame)[0]
                hybrid = HybridDetector(proposal_provider=lambda f: [Proposal(box, .9, 'rune_plate')])
                with patch('energy_aim.hybrid_detector.detect_partial_pending', wraps=detect_partial_pending) as partial:
                    found = hybrid.detect(frame)
                partial.assert_not_called()
                self.assertEqual([d.state for d in found], [state])
                np.testing.assert_allclose(found[0].center, baseline.center, atol=.02)
                np.testing.assert_allclose(found[0].light_centers, baseline.light_centers, atol=.02)

    def test_wrong_center_activated_pair_keeps_three_lamp_search(self):
        frame = cross(np.zeros((320, 480, 3), np.uint8), (235, 160), missing=1, angle=-.36)
        # A distant background bar can pair with a real lamp into a coherent
        # but displaced activated detection. It must not suppress local search.
        left = np.array([235, 160]) - 26 * np.array([math.cos(-.36), math.sin(-.36)])
        ghost_center = np.array([255., 145.])
        extra = 2 * ghost_center - left
        bar(frame, extra, -.5, length=23., width=5.)
        baseline = Detector().detect(frame)
        self.assertTrue(any(d.state == 'activated' and d.confidence >= .8
                            and np.linalg.norm(d.center - [235, 160]) > .12 * 110 for d in baseline))
        hybrid = HybridDetector(proposal_provider=lambda f: [
            Proposal((180, 105, 290, 215), .9, 'rune_plate')])
        with patch('energy_aim.hybrid_detector.detect_partial_pending', wraps=detect_partial_pending) as partial:
            found = hybrid.detect(frame)
        partial.assert_called_once()
        partials = [d for d in found if d.state == 'partial_pending']
        self.assertEqual(len(partials), 1)
        self.assertLess(float(np.linalg.norm(partials[0].center - [235, 160])), 1.5)

    def test_archived_failed_debug_frame_still_recovers_real_partial_if_available(self):
        # Optional regression on the already-failed annotated debug frame. This
        # is neither training data nor a new held-out/native stage evaluation.
        outputs = Path(__file__).resolve().parents[2]
        archive = outputs / 'YOLO_ROI_严苛场景/原生联调证据'
        source = archive / 'yolo_complex_last_frame.jpg'
        events = archive / 'yolo_complex_events.jsonl'
        weights = Path(__file__).resolve().parents[1] / 'models/rune_plate_harsh_v1.onnx'
        if not all(path.is_file() for path in (source, events, weights)):
            self.skipTest('Optional archived debug frame/log/frozen ONNX model unavailable')
        if importlib.util.find_spec('onnxruntime') is None:
            self.skipTest('Optional ONNX Runtime unavailable')
        from energy_aim.onnx_detector import OnnxProposals
        from energy_aim.partial_geometry import recover_partial_target
        from energy_aim import simulation_geometry as sg
        rows = [json.loads(line) for line in events.read_text().splitlines() if line.strip()]
        last = next(row for row in reversed(rows) if row.get('event') == 'frame')
        feedback = dict(yaw=last['current_yaw_rad'], pitch=last['current_pitch_rad'])
        frame = cv2.imread(str(source))
        provider = OnnxProposals(weights, conf=.25, imgsz=640, device='cpu')
        hybrid = HybridDetector(proposal_provider=provider, padding=.2)
        found = hybrid.detect(frame)
        partials = [d for d in found if d.state == 'partial_pending'
                    and np.linalg.norm(d.center - [698.4, 242.4]) < 8.]
        self.assertEqual(len(partials), 1)
        self.assertEqual(partials[0].light_centers.shape, (3, 2))
        recovery = recover_partial_target(partials[0].light_centers, sg.nominal_camera_matrix(),
                                          np.zeros(5), 'blue', feedback)
        self.assertIsNotNone(recovery)
        self.assertLess(recovery['max_slot_residual_m'], .008)
        np.testing.assert_allclose(recovery['target_world_m'], [.324824, -.116, 1.062482], atol=.003)


if __name__ == '__main__':
    unittest.main()
