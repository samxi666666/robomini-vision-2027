"""Backend selection must preserve the dependency-free classical baseline."""
import builtins
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np

from energy_aim.detector import Detector
from energy_aim.detector_factory import create_detector
from energy_aim.hybrid_detector import HybridDetector, Proposal


def frame_with_target():
    frame = np.zeros((240, 320, 3), np.uint8)
    for x1, y1, x2, y2 in [(126, 117, 140, 122), (180, 117, 194, 122),
                            (157, 86, 162, 100), (157, 140, 162, 154)]:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), -1)
    return frame


class DetectorFactoryTests(unittest.TestCase):
    def test_default_cv_never_imports_ultralytics(self):
        original_import = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name == 'ultralytics' or name.startswith('ultralytics.'):
                raise AssertionError('CV backend attempted optional YOLO import')
            return original_import(name, *args, **kwargs)
        with patch('builtins.__import__', side_effect=guarded):
            detector = create_detector()
            self.assertIsInstance(detector, Detector)
            self.assertEqual([d.state for d in detector.detect(frame_with_target())], ['pending'])

    def test_yolo_requires_explicit_existing_weights(self):
        with self.assertRaisesRegex(ValueError, 'requires local'):
            create_detector('yolo-roi')
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                create_detector('yolo-roi', weights=Path(directory) / 'not_downloaded.pt')

    def test_explicit_backend_and_class_configuration(self):
        with self.assertRaisesRegex(ValueError, 'yolo-roi'):
            create_detector('cv', weights='best.pt')
        with self.assertRaises(ValueError):
            create_detector('unknown')
        with self.assertRaisesRegex(ValueError, 'class name'):
            create_detector('yolo-roi', weights='best.pt', classes=' , ')

    def test_factory_forwards_allowed_classes_and_filters_proposals(self):
        proposals = [Proposal((105, 65, 215, 175), .9, 'person'),
                     Proposal((105, 65, 215, 175), .7, 'custom_plate')]
        provider = lambda frame: proposals
        with patch('energy_aim.hybrid_detector.UltralyticsProposals', return_value=provider) as adapter:
            detector = create_detector('yolo-roi', color='blue', weights='local_best.pt',
                                       classes=' custom_plate, rune_plate ', conf=.4,
                                       imgsz=960, device='', padding=.3)
        self.assertIsInstance(detector, HybridDetector)
        adapter.assert_called_once_with('local_best.pt', classes=('custom_plate', 'rune_plate'),
                                        conf=.4, imgsz=960, device=None)
        found = detector.detect(frame_with_target())
        self.assertEqual([d.state for d in found], ['pending'])
        self.assertEqual(len(detector.last_rois), 1)
        self.assertEqual(detector.last_roi_proposals[0].class_name, 'custom_plate')
        proposals[:] = [Proposal((105, 65, 215, 175), .99, 'person')]
        self.assertEqual(detector.detect(frame_with_target()), [])
        self.assertEqual(detector.last_rois, [])


if __name__ == '__main__':
    unittest.main()
