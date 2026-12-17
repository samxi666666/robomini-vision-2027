"""No camera, ROS or annotations from the evaluator are needed."""

import unittest
import cv2
import numpy as np
from energy_aim.sector_check import sector_lamps, proposal_view
from energy_aim.hybrid_detector import HybridDetector, Proposal


def patch(arms, angle=0.0, red=False):
    image = np.full((150, 150, 3), 22, dtype=np.uint8)
    for i in arms:
        t = i * np.pi / 2 + angle
        pos = np.array([75.0, 75.0]) + 25 * np.array([np.cos(t), np.sin(t)])
        polygon = cv2.boxPoints((tuple(pos), (19.0, 10.0), np.rad2deg(t)))
        cv2.fillConvexPoly(
            image,
            np.rint(polygon).astype(np.int32),
            (0, 22, 106) if red else (106, 64, 0),
        )
    return image


def check(image, color="blue"):
    return sector_lamps(image, color, np.array([75.0, 75.0]), 102.0)


class SectorTests(unittest.TestCase):
    def test_measured_rotated_cross(self):
        for red in (True, False):
            for theta in (0.0, 0.2, 0.5, 0.85, 1.1):
                image = patch(range(4), theta, red)
                before = image.copy()
                det, _ = check(image, "red" if red else "blue")
                self.assertEqual(det.state, "pending")
                self.assertEqual(det.light_centers.shape, (4, 2))
                np.testing.assert_allclose(det.center, [75.0, 75.0], atol=1)
                for x, y in np.rint(det.light_centers).astype(int):
                    self.assertGreater(image[y, x, 2 if red else 0], 80)
                np.testing.assert_array_equal(image, before)

    def test_pair_vs_adjacent(self):
        self.assertEqual(check(patch([0, 2], 0.27))[0].state, "activated")
        self.assertIsNone(check(patch([0, 1], 0.27))[0])

    def test_hidden_fourth_is_not_invented(self):
        det, veto = check(patch([0, 1, 2], 0.23))
        self.assertIsNone(det)
        self.assertTrue(veto)

    def test_unrelated_colors(self):
        self.assertIsNone(check(patch(range(4)), "red")[0])
        self.assertIsNone(check(np.full((150, 150, 3), 194, np.uint8))[0])

    def test_crop_margin(self):
        self.assertIsNone(check(patch(range(4))[:100])[0])

    def test_no_bar_across_hub(self):
        image = patch([])
        cv2.line(image, (29, 75), (121, 75), (150, 70, 0), 10)
        self.assertIsNone(check(image)[0])

    def test_clear_or_dim_proposals(self):
        good = np.full((240, 360, 3), 165, np.uint8)
        self.assertIs(proposal_view(good)[0], good)
        self.assertEqual(proposal_view(good // 3)[1], "gain")
        self.assertEqual(proposal_view(good[:12])[1], "raw")

    def test_single_call_keeps_unmodified_roi(self):
        image = np.random.default_rng(559).integers(0, 180, (220, 340, 3), np.uint8)
        image[40:190, 85:235] = patch(range(4))
        before = image.copy()
        seen = []

        def propose(view):
            seen.append(view)
            return [Proposal((109, 64, 211, 166), 0.90, "rune_plate")]

        model = HybridDetector(proposal_provider=propose)
        det = model.detect(image)
        self.assertEqual(len(seen), 1)
        self.assertEqual(model.view_mode, "denoise")
        self.assertFalse(np.shares_memory(seen[0], image))
        np.testing.assert_array_equal(before, image)
        np.testing.assert_allclose(det[0].center, [160, 115], atol=1)
        model.detect(np.zeros_like(image))
        self.assertEqual((model.sector_count, model.pair_vetoes), (0, 0))

    def test_previous_profile_uses_original(self):
        frame = patch([0, 2])
        seen = []
        detector = HybridDetector(
            proposal_provider=lambda im: seen.append(im) or [], sector_check=False
        )
        self.assertFalse(detector.detect(frame))
        self.assertIs(frame, seen[0])
