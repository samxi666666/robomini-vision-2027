"""Synthetic geometry checks; these do not measure official-scene accuracy."""
import math
import unittest
import cv2
import numpy as np
from energy_aim.detector import Detector


def draw_target(image, center, state, angle=0., color=(255, 0, 0), radius=26):
    count = range(4) if state == "pending" else [0, 2]
    for j in count:
        a = angle + j * math.pi / 2
        p = np.array(center) + radius * np.array([math.cos(a), math.sin(a)])
        box = cv2.boxPoints((tuple(p), (15., 5.), math.degrees(a)))
        cv2.fillConvexPoly(image, np.rint(box).astype(np.int32), color)
    return image


class DetectorTests(unittest.TestCase):
    def image(self):
        return np.zeros((360, 640, 3), dtype=np.uint8)

    def test_rotated_pending_and_activated(self):
        for angle in [0, 0.2, 0.78, 1.1, 1.7, 2.6]:
            with self.subTest(angle=angle):
                image = self.image()
                draw_target(image, (140, 170), "pending", angle)
                draw_target(image, (390, 170), "activated", angle + 0.4)
                detected = Detector().detect(image)
                self.assertEqual([d.state for d in detected], ["pending", "activated"])
                self.assertLess(np.linalg.norm(detected[0].center - [140, 170]), 1.)
                self.assertEqual(detected[0].light_centers.shape, (4, 2))

    def test_multiple_targets_no_cross_target_pairs(self):
        image = self.image()
        centers = [(80, 80), (290, 80), (500, 80), (170, 265), (420, 265)]
        for i, center in enumerate(centers):
            draw_target(image, center, "pending" if i == 3 else "activated", i * 0.61)
        detected = Detector().detect(image)
        self.assertEqual(len(detected), 5)
        self.assertEqual(sum(d.state == "pending" for d in detected), 1)

    def test_team_color(self):
        image = self.image()
        draw_target(image, (140, 160), "pending", 0.45, (0, 0, 255))
        draw_target(image, (430, 160), "activated", 1.2)
        red = Detector("red").detect(image)
        blue = Detector("blue").detect(image)
        self.assertEqual([d.state for d in red], ["pending"])
        self.assertEqual([d.state for d in blue], ["activated"])
        self.assertLess(np.linalg.norm(red[0].center - [140, 160]), 1.)

    def test_three_bars_abstain(self):
        image = self.image()
        draw_target(image, (140, 160), "pending")
        image[185:200, 125:155] = 0  # Remove lower arm.
        self.assertEqual(Detector().detect(image), [])

    def test_noise_and_round_blobs(self):
        image = self.image()
        draw_target(image, (140, 160), "pending", 0.3)
        rng = np.random.default_rng(42)
        for x, y in rng.integers([0, 0], [640, 360], (150, 2)):
            cv2.circle(image, (int(x), int(y)), 1, (255, 0, 0), -1)
        cv2.circle(image, (500, 200), 15, (255, 0, 0), -1)
        detected = Detector().detect(image)
        self.assertEqual([d.state for d in detected], ["pending"])

    def test_single_bar_or_dark_no_target(self):
        image = self.image()
        self.assertEqual(Detector().detect(image), [])
        cv2.rectangle(image, (100, 100), (120, 105), (255, 0, 0), -1)
        self.assertEqual(Detector().detect(image), [])

    def test_invalid_color(self):
        with self.assertRaises(ValueError):
            Detector("green")


if __name__ == "__main__":
    unittest.main()
