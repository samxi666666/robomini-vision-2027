"""Independent telemetry labels must not learn fake cross-shaped backgrounds."""
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "rune_projected_dataset", Path(__file__).parents[1]/"tools/prepare_projected_dataset.py")
PROJECT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROJECT)
sg = PROJECT.sg


class ProjectedDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source, self.output = self.root/"raw", self.root/"projected"
        for index, name in enumerate(("train_capture", "val_capture", "test_capture")):
            self.make_session(name, hub=.1*index)

    def make_session(self, name, hub=0., states=None, blank=False, transition=False, gap=.1,
                     color="blue", yaw=0., pitch=.16):
        states = ["off", "off", "pending", "off", "off"] if states is None else states
        directory = self.source/name
        (directory/"images").mkdir(parents=True, exist_ok=True)
        K = sg.nominal_camera_matrix()
        metadata = dict(color=color, verified_background=False,
                        camera=dict(K=K.ravel().tolist(), dist=[], width=1280, height=720))
        (directory/"session.json").write_text(json.dumps(metadata))
        frame = np.zeros((720, 1280, 3), np.uint8)
        bgr = (255, 60, 0) if color == "blue" else (0, 20, 255)
        # A false cross outside every true plate: must never generate a label.
        cv2.rectangle(frame, (70, 55), (95, 65), bgr, -1)
        cv2.rectangle(frame, (78, 45), (88, 75), bgr, -1)
        if not blank:
            for plate_id, state in enumerate(states):
                if state == "off":
                    continue
                angle = float(PROJECT.BASE_ANGLES[color][plate_id]-hub)
                side = -1 if color == "blue" else 1
                center = np.array([.35*math.cos(angle), side*.128, .928+.35*math.sin(angle)])
                # Use the already independently tested geometry forward helper,
                # not the new projected-box implementation, to draw real lamps.
                for phase in [0., math.pi/2, math.pi, 3*math.pi/2]:
                    point = center + .0475*np.array([math.cos(phase), 0., math.sin(phase)])
                    pixel = sg.world_point_to_pixel(point, K, color, yaw, pitch)
                    if pixel is not None:
                        x, y = np.rint(pixel).astype(int)
                        cv2.rectangle(frame, (x-5, y-3), (x+5, y+3), bgr, -1)
        self.assertTrue(cv2.imwrite(str(directory/"images/000001.jpg"), frame))
        (directory/"frames.jsonl").write_text(json.dumps(dict(image="images/000001.jpg", sim_stamp_s=1.))+"\n")
        rows = []
        for index, stamp in enumerate([1-gap/2, 1+gap/2]):
            actual = ["off"]*5 if transition and index else states
            rows += [dict(kind="rune", receive_sim_s=stamp+.005,
                          data=dict(stamp=stamp, hub_angle=hub, speed=0., targets=actual)),
                     dict(kind="launcher", receive_sim_s=stamp+.005,
                          data=dict(stamp=stamp, yaw=yaw, pitch=pitch, yaw_vel=0., pitch_vel=0.))]
        (directory/"telemetry.jsonl").write_text("\n".join(json.dumps(r) for r in rows)+"\n")

    def prepare(self, **kwargs):
        args = dict(source=self.source, output=self.output, train_sessions=["train_capture"],
                    val_sessions=["val_capture"], test_sessions=["test_capture"])
        args.update(kwargs)
        return PROJECT.prepare_projected_dataset(**args)

    def train_entry(self, report):
        return next(r for r in report["images"] if r["split"] == "train")

    def test_projection_labels_true_lit_plate_and_ignores_false_cross(self):
        report = self.prepare()
        self.assertEqual(report["totals"]["projected_images"], 3)
        self.assertFalse(report["human_ground_truth"])
        self.assertEqual(report["label_source"], "simulator_projected_approx")
        for entry in report["images"]:
            self.assertEqual(entry["status"], "simulator_projected_approx")
            self.assertEqual(entry["session"], entry["split"]+"_capture")
            self.assertEqual(len(entry["candidate_boxes"]), 1)
            box = entry["candidate_boxes"][0]
            self.assertEqual(box["plate_id"], 2)
            self.assertEqual(box["state_hint"], "pending")
            self.assertGreater(box["pixel_xyxy"][0], 100)
            fields = (self.output/entry["output_label"]).read_text().split()
            self.assertEqual(fields[0], "0")
            self.assertTrue(all(0 < float(v) <= 1 for v in fields[1:]))
            self.assertGreater(box["visible_team_color_pixels"], 8)

    def test_stable_all_off_is_independent_hard_negative_despite_fake_cross(self):
        self.make_session("train_capture", states=["off"]*5)
        report = self.prepare()
        entry = self.train_entry(report)
        self.assertEqual(entry["status"], "simulator_projected_approx")
        self.assertTrue(entry["hard_negative"])
        self.assertEqual((self.output/entry["output_label"]).read_text(), "")
        self.assertEqual(entry["candidate_boxes"], [])

    def test_lit_but_fully_hidden_is_review_never_negative(self):
        self.make_session("train_capture", blank=True)
        entry = self.train_entry(self.prepare())
        self.assertEqual(entry["status"], "review")
        self.assertFalse(entry["hard_negative"])
        self.assertIsNone(entry["output_label"])
        self.assertIn("lit_plate_has_no_confirmed_visible_team_color", entry["reasons"])

    def test_light_transition_and_old_telemetry_go_to_review(self):
        self.make_session("train_capture", transition=True)
        entry = self.train_entry(self.prepare())
        self.assertIn("actual_light_state_transition_near_image", entry["reasons"])
        # A new output is required for each run; never overwrite existing labels.
        self.make_session("train_capture", gap=.4)
        entry = self.train_entry(self.prepare(output=self.root/"old_telemetry"))
        self.assertEqual(entry["status"], "review")
        self.assertIn("rune_telemetry_gap_exceeds_limit", entry["reasons"])

    def test_offscreen_lit_plate_is_review_not_background(self):
        self.make_session("train_capture", yaw=1.)
        entry = self.train_entry(self.prepare())
        self.assertEqual(entry["status"], "review")
        self.assertIsNone(entry["output_label"])
        self.assertFalse(entry["background_attested"])

    def test_bad_metadata_overlap_and_overwrite_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "more than once"):
            self.prepare(val_sessions=["train_capture"])
        self.assertFalse(self.output.exists())
        (self.source/"train_capture/session.json").write_text('{"color":"blue"}')
        with self.assertRaisesRegex(ValueError, "camera metadata"):
            self.prepare()
        self.assertFalse(self.output.exists())
        self.output.mkdir()
        (self.output/"keep.txt").write_text("keep")
        with self.assertRaisesRegex(ValueError, "nonempty"):
            self.prepare()

    def test_source_stamps_and_wrap_interpolation_are_used_not_arrival(self):
        self.assertAlmostEqual(PROJECT._angle(math.pi-.02, -math.pi+.02, .5), math.pi)
        path = self.source/"train_capture/telemetry.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            row["receive_sim_s"] = 9999.  # Collector arrival times do not align pose.
        path.write_text("\n".join(json.dumps(row) for row in rows))
        self.assertEqual(self.train_entry(self.prepare())["status"], "simulator_projected_approx")


if __name__ == "__main__":
    unittest.main()
