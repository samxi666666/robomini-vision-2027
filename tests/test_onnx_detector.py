"""Injected static ONNX sessions; no runtime installation or model download."""
import builtins
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from energy_aim.hybrid_detector import HybridDetector
from energy_aim.onnx_detector import OnnxProposals, letterbox_bgr
from energy_aim.detector_factory import create_detector


class FakeSession:
    def __init__(self, names=None, shape=(1, 3, 640, 640), output_shape=None,
                 names_literal=None, input_type='tensor(float)', providers=None):
        self.names = {0: 'rune_plate'} if names is None else names
        self.names_literal = repr(self.names) if names_literal is None else names_literal
        self.input = SimpleNamespace(name='images', shape=list(shape), type=input_type)
        expected = (1, 4 + len(self.names), 8400)
        self.output = SimpleNamespace(name='output0', shape=list(output_shape or expected), type='tensor(float)')
        self.prediction = np.zeros(expected, np.float32)
        self.providers = ['CPUExecutionProvider'] if providers is None else providers
        self.calls = []

    def get_inputs(self):
        return [self.input]

    def get_outputs(self):
        return [self.output]

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map={'names': self.names_literal})

    def get_providers(self):
        return self.providers

    def run(self, names, feeds):
        self.calls.append((names, feeds))
        return [self.prediction]

    def box(self, index, xyxy, scores=(.9,)):
        x0, y0, x1, y1 = xyxy
        self.prediction[0, :4, index] = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
        self.prediction[0, 4:, index] = scores
        return self


class OnnxProposalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.weights = Path(self.temp.name) / 'local_task.onnx'
        self.weights.write_bytes(b'injected-session fixture, not a real model')

    def tearDown(self):
        self.temp.cleanup()

    def test_constructor_is_lazy_and_requires_local_onnx(self):
        original_import = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name.split('.')[0] in {'onnxruntime', 'ultralytics', 'torch'}:
                raise AssertionError('Constructor imported an optional inference dependency')
            return original_import(name, *args, **kwargs)
        with patch('builtins.__import__', side_effect=guarded):
            provider = OnnxProposals(self.weights)
            self.assertIsNone(provider._session)
            with self.assertRaises(FileNotFoundError):
                OnnxProposals(self.weights.parent / 'never_download.onnx')
        with self.assertRaisesRegex(ValueError, 'only device=cpu'):
            OnnxProposals(self.weights, device='mps')
        with self.assertRaises(ValueError):
            OnnxProposals(self.weights, imgsz=641)

    def test_wide_and_tall_letterbox_restore_original_coordinates(self):
        cases = [((720, 1280), [50, 240, 150, 340]),
                 ((1280, 720), [190, 100, 290, 200])]
        for (height, width), model_box in cases:
            with self.subTest(shape=(height, width)):
                frame = np.full((height, width, 3), [10, 20, 30], dtype=np.uint8)
                session = FakeSession().box(0, model_box)
                provider = OnnxProposals(self.weights, session=session)
                found = provider(frame)
                self.assertEqual(len(found), 1)
                np.testing.assert_allclose(found[0].xyxy, [100, 200, 300, 400], atol=1e-5)
                self.assertAlmostEqual(found[0].confidence, .9, places=6)
                self.assertEqual(found[0].class_name, 'rune_plate')
                output_names, inputs = session.calls[0]
                self.assertEqual(output_names, ['output0'])
                blob = inputs['images']
                self.assertEqual(blob.shape, (1, 3, 640, 640))
                self.assertEqual(blob.dtype, np.float32)
                self.assertTrue(blob.flags.c_contiguous)
                np.testing.assert_allclose(blob[0, :, 320, 320], [30/255, 20/255, 10/255], atol=1e-7)
                np.testing.assert_allclose(blob[0, :, 0, 0], [114/255] * 3, atol=1e-7)

    def test_odd_size_uses_integer_padding_and_per_axis_resize_gain(self):
        frame = np.zeros((375, 721, 3), np.uint8)
        blob, info = letterbox_bgr(frame, 640)
        self.assertEqual((info.left, info.top), (0, 153))
        self.assertEqual(blob.shape, (1, 3, 640, 640))
        gain_x, gain_y = 640 / 721, 333 / 375
        session = FakeSession().box(0, [100 * gain_x, 50 * gain_y + 153,
                                       300 * gain_x, 200 * gain_y + 153])
        found = OnnxProposals(self.weights, session=session)(frame)
        np.testing.assert_allclose(found[0].xyxy, [100, 50, 300, 200], atol=5e-5)

    def test_nms_point_seven_suppresses_duplicate_but_keeps_neighbor(self):
        session = FakeSession().box(0, [100, 250, 200, 350], (.95,))
        session.box(1, [102, 250, 202, 350], (.90,))  # IoU > .7, suppress.
        session.box(2, [125, 250, 225, 350], (.80,))  # IoU .6, keep.
        found = OnnxProposals(self.weights, session=session)(np.zeros((640, 640, 3), np.uint8))
        self.assertEqual(len(found), 2)
        np.testing.assert_allclose([p.xyxy for p in found], [[100, 250, 200, 350], [125, 250, 225, 350]])

    def test_exact_class_filter_and_best_class_before_filter(self):
        session = FakeSession(names={0: 'rune_plate', 1: 'distractor'})
        session.box(0, [100, 100, 200, 200], (.8, .9))
        session.box(1, [300, 100, 400, 200], (.9, .1))
        found = OnnxProposals(self.weights, session=session)(np.zeros((640, 640, 3), np.uint8))
        self.assertEqual(len(found), 1)
        np.testing.assert_allclose(found[0].xyxy, [300, 100, 400, 200])
        with self.assertRaisesRegex(ValueError, 'exact classes'):
            OnnxProposals(self.weights, classes=('Rune_Plate',), session=FakeSession())(
                np.zeros((640, 640, 3), np.uint8))

    def test_nms_is_class_aware_when_both_exact_classes_allowed(self):
        session = FakeSession(names={0: 'rune_plate', 1: 'distractor'})
        session.box(0, [100, 100, 200, 200], (.9, .1))
        session.box(1, [100, 100, 200, 200], (.1, .8))
        found = OnnxProposals(self.weights, classes=('rune_plate', 'distractor'), session=session)(
            np.zeros((640, 640, 3), np.uint8))
        self.assertEqual([p.class_name for p in found], ['rune_plate', 'distractor'])

    def test_metadata_uses_safe_literal_and_requires_task_class(self):
        for session, message in [
            (FakeSession(names_literal="{0: __import__('os').getcwd()}"), 'safe literal'),
            (FakeSession(names={0: 'person'}), 'lacks rune_plate'),
            (FakeSession(names={1: 'rune_plate'}), 'contiguous'),
        ]:
            with self.subTest(message=message):
                with patch('builtins.eval', side_effect=AssertionError('eval is forbidden')):
                    with self.assertRaisesRegex(ValueError, message):
                        OnnxProposals(self.weights, session=session)(np.zeros((640, 640, 3), np.uint8))

    def test_dynamic_wrong_dtype_transposed_or_objectness_shapes_rejected(self):
        sessions = [FakeSession(shape=('batch', 3, 640, 640)),
                    FakeSession(shape=(1, 3, 320, 320)),
                    FakeSession(input_type='tensor(float16)'),
                    FakeSession(output_shape=(1, 8400, 5)),
                    FakeSession(output_shape=(1, 6, 8400)),
                    FakeSession(output_shape=(1, 5, 8399))]
        for session in sessions:
            with self.subTest(shape=session.input.shape, output=session.output.shape, dtype=session.input.type):
                with self.assertRaises(ValueError):
                    OnnxProposals(self.weights, session=session)(np.zeros((640, 640, 3), np.uint8))
                self.assertEqual(session.calls, [])

    def test_runtime_output_shape_mismatch_rejected(self):
        session = FakeSession()
        session.prediction = np.zeros((1, 8400, 5), np.float32)
        with self.assertRaisesRegex(ValueError, 'Runtime ONNX output'):
            OnnxProposals(self.weights, session=session)(np.zeros((640, 640, 3), np.uint8))

    def test_empty_invalid_and_padding_only_boxes_are_not_proposals(self):
        session = FakeSession()
        session.box(0, [310, 40, 330, 60], (.9,))  # Entirely in top letterbox pad.
        session.box(1, [50, 240, 50, 340], (.9,))  # Zero width.
        session.box(2, [50, 240, 150, 340], (.25,))  # Strict > conf, like Ultralytics.
        session.box(3, [50, 240, 150, 340], (float('nan'),))
        self.assertEqual(OnnxProposals(self.weights, session=session)(np.zeros((720, 1280, 3), np.uint8)), [])
        self.assertEqual(OnnxProposals(self.weights, session=FakeSession())(np.zeros((640, 640, 3), np.uint8)), [])

    def test_restored_boxes_are_clipped_to_original_frame(self):
        session = FakeSession().box(0, [-10, 130, 50, 190])
        found = OnnxProposals(self.weights, session=session)(np.zeros((720, 1280, 3), np.uint8))
        np.testing.assert_allclose(found[0].xyxy, [0, 0, 100, 100])

    def test_injected_session_needs_no_optional_runtime_or_torch(self):
        session = FakeSession().box(0, [100, 100, 200, 200])
        provider = OnnxProposals(self.weights, session=session)
        original_import = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name.split('.')[0] in {'onnxruntime', 'ultralytics', 'torch'}:
                raise AssertionError('Injected ONNX path imported heavy runtime')
            return original_import(name, *args, **kwargs)
        with patch('builtins.__import__', side_effect=guarded):
            self.assertEqual(len(provider(np.zeros((640, 640, 3), np.uint8))), 1)

    def test_factory_routes_only_onnx_suffix_to_onnx_provider(self):
        provider = lambda frame: []
        with patch('energy_aim.onnx_detector.OnnxProposals', return_value=provider) as adapter:
            with patch('energy_aim.hybrid_detector.UltralyticsProposals', side_effect=AssertionError('wrong backend')):
                detector = create_detector('yolo-roi', weights=self.weights, classes='rune_plate',
                                           conf=.3, imgsz=640, device='cpu', padding=.2)
        self.assertIsInstance(detector, HybridDetector)
        self.assertIs(detector.proposal_provider, provider)
        adapter.assert_called_once_with(self.weights, classes=('rune_plate',), conf=.3, imgsz=640, device='cpu')


if __name__ == '__main__':
    unittest.main()
