"""Session isolation and conservative pseudo-label export contracts."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "prepare_rune_yolo_dataset", Path(__file__).parents[1]/"tools/prepare_yolo_dataset.py")
PREPARE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREPARE)


def cross_image(cx=128, cy=128, color="blue"):
    frame = np.zeros((256, 256, 3), np.uint8)
    bgr = (255, 0, 0) if color == "blue" else (0, 0, 255)
    for x0, y0, x1, y1 in [(cx-5, cy-50, cx+5, cy-29),
                          (cx-5, cy+29, cx+5, cy+50),
                          (cx-50, cy-5, cx-29, cy+5),
                          (cx+29, cy-5, cx+50, cy+5)]:
        cv2.rectangle(frame, (x0, y0), (x1, y1), bgr, -1)
    return frame


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root/"raw"
        self.output = self.root/"dataset"
        for index, session in enumerate(("train_capture", "val_capture", "test_capture")):
            self.make_session(session, cross_image(112+16*index))

    def make_session(self, name, image, metadata=None):
        directory = self.source/name/"images"
        directory.mkdir(parents=True, exist_ok=True)
        self.assertTrue(cv2.imwrite(str(directory/"000001.jpg"), image))
        if metadata is not None:
            (directory.parent/"session.json").write_text(json.dumps(metadata))

    def prepare(self, **kwargs):
        params = dict(source=self.source, output=self.output,
                      train_sessions=["train_capture"], val_sessions=["val_capture"],
                      test_sessions=["test_capture"], color="blue")
        params.update(kwargs)
        return PREPARE.prepare_dataset(**params)

    def test_whole_sessions_and_full_component_boxes_are_preserved(self):
        report = self.prepare()
        self.assertEqual(report["totals"]["pseudo_images"], 3)
        self.assertEqual(report["totals"]["review_images"], 0)
        self.assertFalse(report["human_ground_truth"])
        self.assertTrue(report["manual_review_required"])
        self.assertIn(str(self.output.resolve()), (self.output/"dataset.yaml").read_text())
        for entry in report["images"]:
            self.assertEqual(entry["session"], entry["split"]+"_capture")
            self.assertEqual(entry["label_status"], "pseudo_unreviewed")
            fields = (self.output/entry["output_label"]).read_text().split()
            self.assertEqual(fields[0], "0")
            cx, cy, width, height = map(float, fields[1:])
            self.assertTrue(all(0 < v <= 1 for v in (cx, cy, width, height)))
            self.assertGreaterEqual(cx-width/2, 0)
            self.assertLessEqual(cx+width/2, 1)
            frame = cv2.imread(entry["source"])
            detector = PREPARE.Detector("blue")
            detection = detector.detect(frame)[0]
            center_span = np.ptp(detection.light_centers, axis=0)
            # Boxes cover the full nominal plate, beyond just lit-strip extent.
            self.assertGreater(width*frame.shape[1], center_span[0]+10)
            self.assertGreater(height*frame.shape[0], center_span[1]+10)
            expected_radius = np.max(np.linalg.norm(
                detection.light_centers-detection.center, axis=1)) * (.0975/.0475)
            self.assertGreaterEqual(width*frame.shape[1]+1e-5, 2*expected_radius)
            self.assertGreaterEqual(height*frame.shape[0]+1e-5, 2*expected_radius)
            ys, xs = np.nonzero(detector.last_mask)
            x0, y0, x1, y1 = entry["candidate_boxes"][0]["pixel_xyxy"]
            self.assertLessEqual(x0, xs.min())
            self.assertGreater(x1, xs.max())
            self.assertLessEqual(y0, ys.min())
            self.assertGreater(y1, ys.max())

    def test_unrecognized_empty_image_is_review_not_negative(self):
        self.make_session("train_capture", np.zeros((256, 256, 3), np.uint8))
        report = self.prepare()
        entry = next(e for e in report["images"] if e["split"] == "train")
        self.assertEqual(entry["status"], "review")
        self.assertIsNone(entry["output_label"])
        self.assertIn("no_detection_not_verified_background", entry["reasons"])
        self.assertTrue((self.output/entry["review_preview"]).is_file())
        self.assertEqual(list((self.output/"labels/train").iterdir()), [])

    def test_only_explicit_background_attestation_allows_empty_label(self):
        self.make_session("train_capture", np.zeros((256, 256, 3), np.uint8),
                          {"verified_background": True, "color": "blue"})
        report = self.prepare()
        entry = next(e for e in report["images"] if e["split"] == "train")
        self.assertEqual(entry["status"], "pseudo")
        self.assertTrue(entry["background_attested"])
        self.assertFalse(entry["human_ground_truth"])
        self.assertEqual((self.output/entry["output_label"]).read_text(), "")

    def test_multiple_pending_frames_go_to_review(self):
        image = np.zeros((256, 512, 3), np.uint8)
        image[:, :256] = cross_image()
        image[:, 256:] = cross_image()
        self.make_session("train_capture", image)
        report = self.prepare()
        entry = next(e for e in report["images"] if e["split"] == "train")
        self.assertEqual(entry["status"], "review")
        self.assertIn("multiple_pending_candidates", entry["reasons"])

    def test_blurred_frame_is_review_not_silent_negative(self):
        self.make_session("train_capture", cv2.GaussianBlur(cross_image(), (31, 31), 7.))
        report = self.prepare()
        entry = next(e for e in report["images"] if e["split"] == "train")
        self.assertEqual(entry["status"], "review")
        self.assertIsNone(entry["output_label"])
        self.assertTrue(set(entry["reasons"]) & {
            "blur_or_insufficient_local_detail", "no_detection_not_verified_background"})

    def test_metadata_color_overrides_fallback(self):
        self.make_session("train_capture", cross_image(color="red"), {"color": "red"})
        report = self.prepare(color="blue")
        entry = next(e for e in report["images"] if e["split"] == "train")
        self.assertEqual(entry["color"], "red")
        self.assertEqual(entry["status"], "pseudo")

    def test_full_plate_clipping_is_review_even_when_all_lamps_fit(self):
        # The leftmost lamp fits, while the larger circular plate would not.
        self.make_session("train_capture", cross_image(cx=60))
        report = self.prepare()
        entry = next(e for e in report["images"] if e["split"] == "train")
        self.assertEqual(entry["status"], "review")
        self.assertIn("estimated_full_plate_is_clipped", entry["reasons"])

    def test_bad_session_assignments_and_nonempty_output_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "more than once"):
            self.prepare(val_sessions=["train_capture"])
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.prepare(test_sessions=["unknown"])
        with self.assertRaisesRegex(ValueError, "direct directory"):
            self.prepare(train_sessions=["../raw"])
        self.assertFalse(self.output.exists())
        self.output.mkdir()
        (self.output/"keep.txt").write_text("keep")
        with self.assertRaisesRegex(ValueError, "nonempty"):
            self.prepare()
        self.assertEqual((self.output/"keep.txt").read_text(), "keep")

    def test_unreadable_image_and_invalid_metadata_fail_before_output(self):
        image = self.source/"train_capture/images/000001.jpg"
        original = image.read_bytes()
        image.write_bytes(b"not a JPEG")
        with self.assertRaisesRegex(ValueError, "Unreadable"):
            self.prepare()
        self.assertFalse(self.output.exists())
        image.write_bytes(original)
        (image.parent.parent/"session.json").write_text('{"verified_background": "true"}')
        with self.assertRaisesRegex(ValueError, "JSON boolean"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_duplicate_encoded_frames_cannot_leak_across_splits(self):
        original = (self.source/"train_capture/images/000001.jpg").read_bytes()
        (self.source/"val_capture/images/000001.jpg").write_bytes(original)
        report = self.prepare()
        for entry in report["images"]:
            if entry["split"] in ("train", "val"):
                self.assertEqual(entry["status"], "review")
                self.assertIn("identical_encoded_frame_in_multiple_splits", entry["reasons"])


if __name__ == "__main__":
    unittest.main()
