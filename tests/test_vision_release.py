"""Unit and ONNX integration tests for the 720p visual package."""
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock
import cv2
import numpy as np

from energy_aim.app import PROFILE, configure_camera, verify_size, source_type
from energy_aim.hybrid_detector import HybridDetector, Proposal
from energy_aim.roi_recovery import contrast_mask
from tools.compare_lights import sample, evaluate, WEIGHTS
from energy_aim.onnx_detector import OnnxProposals


def fixture(color='blue', count=4, brightness=82):
    frame = np.full((240, 360, 3), 14, np.uint8)
    value = (brightness, brightness//2, 0) if color=='blue' else (6, 11, brightness)
    for x, y, w, h in [(155,120,21,11),(205,120,21,11),(180,95,11,21),(180,145,11,21)][:count]:
        cv2.rectangle(frame,(x-w//2,y-h//2),(x+w//2,y+h//2),value,-1)
    return frame


def hybrid(color='blue', adaptive=True, confidence=.8):
    return HybridDetector(color, adaptive_roi=adaptive,
        proposal_provider=lambda _: [Proposal((128, 68, 232, 172),confidence,'rune_plate')])


class CameraProfileTests(TestCase):
    def test_capture_profile_has_no_invented_intrinsics(self):
        p=json.loads(PROFILE.read_text())
        self.assertEqual(p['image_size'], [1280,720])
        record=json.loads((PROFILE.parents[1]/'releases/dcxw100/audit.json').read_text())
        self.assertEqual(p,record['profile'])
        self.assertEqual(p['used_views'],47)
        self.assertEqual(len(p['dist']),5)
        self.assertFalse(p['remap_by_default'])

    def test_capture_requests_correct_size(self):
        cap=Mock()
        configure_camera(cap,(1280,720))
        cap.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH,1280)
        cap.set.assert_any_call(cv2.CAP_PROP_FRAME_HEIGHT,720)

    def test_driver_ignoring_capture_request(self):
        with self.assertRaisesRegex(ValueError,'640x480'):
            verify_size(np.zeros((480,640,3), np.uint8), (1280,720))

    def test_preview_resolution_lock(self):
        image=np.zeros((720,1280,3),np.uint8)
        self.assertEqual(verify_size(image,None),(1280,720))
        self.assertEqual(verify_size(image,(1280,720)),(1280,720))

    def test_source_routing(self):
        self.assertEqual(source_type('1'),(1,True))
        self.assertEqual(source_type('/dev/video3'),('/dev/video3',True))
        self.assertEqual(source_type('clip.mp4'),('clip.mp4',False))


class LightRecoveryTests(TestCase):
    def test_original_can_be_reproduced(self):
        self.assertFalse(hybrid(adaptive=False).detect(fixture()))

    def test_low_light_full_cross(self):
        for color in ('blue','red'):
            h=hybrid(color)
            found=h.detect(fixture(color))
            self.assertEqual([d.state for d in found],['pending'])
            np.testing.assert_allclose(found[0].center,[180,120],atol=1)
            self.assertEqual(h.recovered_count,1)

    def test_low_light_pair(self):
        self.assertEqual([d.state for d in hybrid().detect(fixture(count=2))],['activated'])

    def test_third_bar_never_becomes_pair(self):
        self.assertFalse(hybrid().detect(fixture(count=3)))

    def test_light_state_is_not_reused(self):
        model=hybrid()
        model.detect(fixture())
        self.assertFalse(model.detect(fixture(count=0)))
        self.assertEqual(model.recovered_count,0)

    def test_normal_image_is_not_reprocessed(self):
        model=hybrid()
        bright=fixture(brightness=255)
        self.assertIsNone(contrast_mask(bright,'blue'))
        self.assertEqual(len(model.detect(bright)),1)
        self.assertEqual(model.recovered_count,0)

    def test_weak_boxes_cannot_initiate_low_light_recovery(self):
        self.assertFalse(hybrid(confidence=.29).detect(fixture()))

    def test_no_recovery_without_box(self):
        self.assertFalse(HybridDetector(proposal_provider=lambda _:[]).detect(fixture()))

    def test_no_edges_or_gray_glare(self):
        for f in (np.full((240,360,3),255,np.uint8), np.zeros((240,360,3),np.uint8)):
            self.assertFalse(hybrid().detect(f))
        f=fixture()
        cropped=HybridDetector(proposal_provider=lambda _:[Proposal((128,68,232,172),.9,'rune_plate')])
        self.assertFalse(cropped.detect(f[:149]))

    def test_no_mutation_or_opposite_color(self):
        img=fixture()
        original=img.copy()
        self.assertFalse(hybrid('red').detect(img))
        np.testing.assert_array_equal(img,original)

    def test_bundled_onnx_720p(self):
        frame,refs=sample(136,'simple')
        found=HybridDetector(proposal_provider=OnnxProposals(WEIGHTS)).detect(frame)
        self.assertEqual(evaluate(found,refs)['pending_tp'],1)
        self.assertGreaterEqual(evaluate(found,refs)['activated_tp'],1)

    def test_on_disk_clutter_no_positive_lamps(self):
        frame,refs=sample(138,'clutter',negative=True)
        model=HybridDetector(proposal_provider=OnnxProposals(WEIGHTS))
        self.assertEqual(evaluate(model.detect(frame),refs)['fp'],0)
