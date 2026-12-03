"""Checks against official asset geometry, not Gazebo end-to-end evidence.

Model values originate in assets/models/energy_rune/model.sdf at upstream commit
7cb65610682e4e8ed74bf958864138d2b225c704. The polygons below are pinhole
projections of lamp front faces. They do not reproduce Ogre rendering or motion
blur. Optional upstream overview check runs only when its source file is present.
"""
from pathlib import Path
import unittest
import math
import cv2
import numpy as np
from energy_aim.detector import Detector


BAR_LENGTH = .041
BAR_WIDTH = .020
BAR_RADIUS = .0475


def projected_target(tilt_deg=0., roll_deg=0., state="pending", color="blue"):
    image = np.zeros((720, 1280, 3), np.uint8)
    # 1280 x 720, HFOV 1.047198 from official launcher model.
    f = 640 / math.tan(1.047198 / 2)
    K = np.array([[f, 0, 640], [0, f, 360], [0, 0, 1.]])
    # Tilt a face about image X. Camera optical coordinate axes: right/down/forward.
    tx, rz = math.radians(tilt_deg), math.radians(roll_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(tx), -math.sin(tx)],
                   [0, math.sin(tx), math.cos(tx)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0],
                   [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    rvec = cv2.Rodrigues(Rx @ Rz)[0]
    tvec = np.array([.10, -.06, 2.0])
    lit = (255, 64, 0) if color == "blue" else (13, 20, 255)
    corners = np.array([[-BAR_LENGTH / 2, -BAR_WIDTH / 2],
                        [BAR_LENGTH / 2, -BAR_WIDTH / 2],
                        [BAR_LENGTH / 2, BAR_WIDTH / 2],
                        [-BAR_LENGTH / 2, BAR_WIDTH / 2]])
    for j in range(4) if state == "pending" else [0, 2]:
        a = j * math.pi / 2
        R2 = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        xy = corners @ R2.T + BAR_RADIUS * np.array([math.cos(a), math.sin(a)])
        points3d = np.column_stack([xy, np.zeros(4)])
        uv = cv2.projectPoints(points3d, rvec, tvec, K, None)[0].reshape(-1, 2)
        cv2.fillConvexPoly(image, np.rint(uv).astype(np.int32), lit)
    center = cv2.projectPoints(np.zeros((1, 3)), rvec, tvec, K, None)[0].reshape(2)
    return image, center


class OfficialAssetGeometryTests(unittest.TestCase):
    def test_projected_pending_model_dimensions(self):
        for color in ["red", "blue"]:
            for tilt in [0, 15, 30, 40]:
                for roll in [0, 22.5, 45, 72]:
                    with self.subTest(color=color, tilt=tilt, roll=roll):
                        frame, expected = projected_target(tilt, roll, color=color)
                        targets = Detector(color).detect(frame)
                        pending = [d for d in targets if d.state == "pending"]
                        self.assertEqual(len(pending), 1)
                        self.assertLess(float(np.linalg.norm(pending[0].center - expected)), 1.2)

    def test_projected_activated_model_dimensions(self):
        for tilt in [0, 15, 30, 40]:
            for roll in [0, 22.5, 45, 72]:
                with self.subTest(tilt=tilt, roll=roll):
                    frame, expected = projected_target(tilt, roll, state="activated")
                    targets = Detector().detect(frame)
                    self.assertEqual([d.state for d in targets], ["activated"])
                    self.assertLess(float(np.linalg.norm(targets[0].center - expected)), 1.5)

    def test_upstream_overview_dark_targets_no_pending(self):
        here = Path(__file__).resolve()
        source = (here.parents[3] / "work/vendor/robomini_sim-"
                  "7cb65610682e4e8ed74bf958864138d2b225c704/demo/field_overview.png")
        if not source.exists():
            self.skipTest("Optional upstream overview image is not bundled in submission")
        frame = cv2.imread(str(source))
        self.assertIsNotNone(frame)
        for color in ["red", "blue"]:
            self.assertFalse(any(d.state == "pending" for d in Detector(color).detect(frame)))


if __name__ == "__main__":
    unittest.main()
