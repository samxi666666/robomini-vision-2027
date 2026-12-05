"""ROI integration tests with deterministic proposals; no trained model needed."""
from pathlib import Path
from types import SimpleNamespace
import json
import math
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from energy_aim.detector import Detector
from energy_aim.hybrid_detector import HybridDetector, Proposal, UltralyticsProposals


def target(frame, center, state="pending", angle=.37):
    for j in range(4) if state == "pending" else [0, 2]:
        a = angle + j * math.pi / 2
        point = np.asarray(center) + 26 * np.array([math.cos(a), math.sin(a)])
        corners = cv2.boxPoints((tuple(point), (15., 5.), math.degrees(a)))
        cv2.fillConvexPoly(frame, np.rint(corners).astype(np.int32), (255, 0, 0))
    return frame


class HybridTests(unittest.TestCase):
    def image(self):
        return np.zeros((360, 640, 3), dtype=np.uint8)

    def test_full_resolution_coordinate_restore_and_geometry_confidence(self):
        frame = target(self.image(), (310, 185))
        proposal = Proposal((260, 135, 360, 235), .13, "rune_plate")
        seen = []
        def provider(source):
            seen.append(source)
            return [proposal]
        hybrid = HybridDetector(proposal_provider=provider)
        found = hybrid.detect(frame)
        direct = Detector().detect(frame)
        self.assertIs(seen[0], frame)
        self.assertEqual(hybrid.last_rois, [(240, 115, 380, 255)])
        self.assertEqual(len(found), 1)
        np.testing.assert_allclose(found[0].center, direct[0].center, atol=.01)
        np.testing.assert_allclose(found[0].light_centers, direct[0].light_centers, atol=.01)
        self.assertAlmostEqual(found[0].confidence, direct[0].confidence, places=5)
        self.assertGreater(found[0].confidence, proposal.confidence)
        json.dumps(hybrid.last_rois)

    def test_activated_complete_plate_roi(self):
        frame = target(self.image(), (310, 185), "activated")
        hybrid = HybridDetector(proposal_provider=lambda f: [
            Proposal((260, 135, 360, 235), .9, "rune_plate")])
        found = hybrid.detect(frame)
        self.assertEqual([d.state for d in found], ["activated"])
        np.testing.assert_allclose(found[0].center, [310, 185], atol=1)

    def test_overlapping_proposals_deduplicate_actual_lamps(self):
        frame = target(self.image(), (210, 180))
        hybrid = HybridDetector(proposal_provider=lambda f: [
            Proposal((155, 125, 265, 235), .8, "rune_plate"),
            Proposal((160, 130, 270, 240), .95, "rune_plate")])
        self.assertEqual(len(hybrid.detect(frame)), 1)
        self.assertEqual(len(hybrid.last_rois), 2)

    def test_high_iou_boxes_keep_independent_adjacent_targets(self):
        frame = target(self.image(), (190, 180))
        target(frame, (300, 180), "activated", angle=.9)
        # IoU is high and both proposal regions overlap both actual plates.
        hybrid = HybridDetector(proposal_provider=lambda f: [
            Proposal((120, 100, 360, 260), .9, "rune_plate"),
            Proposal((130, 100, 370, 260), .8, "rune_plate")])
        found = hybrid.detect(frame)
        self.assertEqual([d.state for d in found], ["pending", "activated"])
        np.testing.assert_allclose([d.center for d in found], [[190, 180], [300, 180]], atol=1.)

    def test_padding_does_not_grant_neighbor_a_proposal(self):
        frame = target(self.image(), (200, 180))
        target(frame, (320, 180), angle=.9)
        # Large padding also reveals the unproposed neighbor; its center lies
        # outside the original box and therefore is not admitted.
        hybrid = HybridDetector(proposal_provider=lambda f: [
            Proposal((150, 130, 250, 230), .9, "rune_plate")], padding=1.5)
        found = hybrid.detect(frame)
        self.assertEqual(len(found), 1)
        np.testing.assert_allclose(found[0].center, [200, 180], atol=1.)

    def test_clamp_out_of_frame_box_and_reset_roi_state(self):
        frame = target(self.image(), (300, 170))
        proposals = [Proposal((-25, -30, 660, 390), .9, "rune_plate")]
        hybrid = HybridDetector(proposal_provider=lambda f: proposals)
        self.assertEqual(len(hybrid.detect(frame)), 1)
        self.assertEqual(hybrid.last_rois, [(0, 0, 640, 360)])
        proposals.clear()
        self.assertEqual(hybrid.detect(frame), [])
        self.assertEqual(hybrid.last_rois, [])

    def test_no_proposals_means_no_full_frame_fallback(self):
        frame = target(self.image(), (300, 170))
        hybrid = HybridDetector(proposal_provider=lambda f: [])
        self.assertEqual(hybrid.detect(frame), [])

    def test_non_target_class_and_invalid_boxes_ignored(self):
        frame = target(self.image(), (300, 170))
        hybrid = HybridDetector(proposal_provider=lambda f: [
            Proposal((250, 120, 350, 220), .9, "person"),
            Proposal((350, 220, 250, 120), .9, "rune_plate"),
            Proposal((math.nan, 120, 350, 220), .9, "rune_plate"),
            Proposal((250, 120, 350, 220), math.nan, "rune_plate"),
            Proposal((900, 900, 950, 950), .9, "rune_plate")])
        self.assertEqual(hybrid.detect(frame), [])
        self.assertEqual(hybrid.last_rois, [])

    def test_configurable_class_name(self):
        frame = target(self.image(), (300, 170))
        hybrid = HybridDetector(proposal_provider=lambda f: [
            Proposal((250, 120, 350, 220), .9, "plate")], classes=("plate",))
        self.assertEqual(len(hybrid.detect(frame)), 1)

    def test_crop_truncated_pending_does_not_become_activated(self):
        frame = target(self.image(), (180, 120), angle=0.)
        # Contains only the two horizontal lamps. A bare Detector sees activated;
        # hybrid must abstain because a full four-arm footprint does not fit.
        roi = frame[114:127, 135:226]
        self.assertEqual([d.state for d in Detector().detect(roi)], ["activated"])
        hybrid = HybridDetector(proposal_provider=lambda f: [
            Proposal((135, 114, 226, 127), .9, "rune_plate")], padding=0.)
        self.assertEqual(hybrid.detect(frame), [])

    def test_lamp_cut_at_crop_edge_rejected(self):
        frame = target(self.image(), (180, 120), angle=0.)
        hybrid = HybridDetector(proposal_provider=lambda f: [
            Proposal((135, 98, 226, 143), .9, "rune_plate")], padding=0.)
        self.assertEqual(hybrid.detect(frame), [])

    def test_target_cut_at_image_edge_rejected(self):
        frame = target(self.image(), (20, 120), angle=0.)
        hybrid = HybridDetector(proposal_provider=lambda f: [
            Proposal((-30, 70, 70, 170), .9, "rune_plate")])
        self.assertEqual(hybrid.detect(frame), [])

    def test_annotate_draws_rois_without_mutating_frame(self):
        frame = target(self.image(), (300, 170))
        original = frame.copy()
        hybrid = HybridDetector(proposal_provider=lambda f: [
            Proposal((250, 120, 350, 220), .9, "rune_plate")])
        marked = hybrid.annotate(frame, hybrid.detect(frame))
        np.testing.assert_array_equal(frame, original)
        self.assertEqual(marked.shape, frame.shape)
        self.assertGreater(np.count_nonzero(marked != frame), 50)


class UltralyticsAdapterTests(unittest.TestCase):
    def test_missing_weights_fail_without_auto_download(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(sys.modules, {"ultralytics": None}):
                with self.assertRaises(FileNotFoundError):
                    UltralyticsProposals(Path(directory) / "yolo11n.pt")

    def test_existing_weights_constructor_is_lazy(self):
        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory) / "best.pt"
            weights.write_bytes(b"test fixture")
            with patch.dict(sys.modules, {"ultralytics": None}):
                provider = UltralyticsProposals(weights)
                with self.assertRaisesRegex(RuntimeError, "optional ultralytics"):
                    provider(np.zeros((10, 10, 3), np.uint8))

    def test_names_filter_and_original_image_boxes(self):
        calls = []
        boxes = SimpleNamespace(xyxy=np.array([[101., 52., 299., 240.],
                                               [20., 30., 70., 90.],
                                               [4., 5., 30., 40.]]),
                                conf=np.array([.88, .99, .10]), cls=np.array([0, 1, 0]))
        class FakeYOLO:
            names = {0: "rune_plate", 1: "person"}
            def __init__(self, filename, task):
                calls.append((filename, task))
            def predict(self, **kwargs):
                calls.append(kwargs)
                return [SimpleNamespace(boxes=boxes)]
        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory) / "best.pt"
            weights.write_bytes(b"test fixture")
            with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=FakeYOLO)}):
                provider = UltralyticsProposals(weights, conf=.25, imgsz=640, device="cpu")
                self.assertEqual(calls, [])
                frame = np.zeros((720, 1280, 3), np.uint8)
                found = provider(frame)
                self.assertEqual(found, [Proposal((101., 52., 299., 240.), .88, "rune_plate")])
                self.assertIs(calls[1]["source"], frame)
                self.assertEqual(calls[1]["classes"], [0])
                self.assertEqual(calls[1]["device"], "cpu")
                self.assertFalse(calls[1]["rect"])
                self.assertEqual(calls[0], (str(weights.resolve()), "detect"))

    def test_stock_model_without_target_class_rejected(self):
        class FakeYOLO:
            names = {0: "person", 32: "sports ball"}
            def __init__(self, *args, **kwargs):
                pass
            def predict(self, **kwargs):
                raise AssertionError("Must reject model before prediction")
        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory) / "coco.pt"
            weights.write_bytes(b"test fixture")
            with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=FakeYOLO)}):
                provider = UltralyticsProposals(weights)
                with self.assertRaisesRegex(ValueError, "lacks requested classes"):
                    provider(np.zeros((100, 100, 3), np.uint8))


if __name__ == "__main__":
    unittest.main()
