"""Regression for the calibrated preview only. No USB device required."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch, MagicMock
import cv2
import numpy as np
from energy_aim.app import PROFILE,open_source
from energy_aim.camera_profile import CameraProfile,PortableProposals
from energy_aim.onnx_detector import OnnxProposals


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.p = json.loads(PROFILE.read_text(encoding='utf-8'))

    def test_nan_rejected(self):
        self.p['dist'][0]=float('nan')
        with self.assertRaises(ValueError):
            CameraProfile(self.p)

    def test_incomplete_matrix(self):
        self.p['K']=None
        with self.assertRaises(ValueError):
            CameraProfile(self.p)

    def test_remap_size(self):
        with self.assertRaises(ValueError):
            CameraProfile(self.p).correct(np.zeros((480,640,3),np.uint8))

    def test_remap_cache(self):
        p=CameraProfile(self.p)
        image=np.zeros((720,1280,3),np.uint8)
        self.assertEqual(p.correct(image).shape,image.shape)
        maps=p.maps
        p.correct(image)
        self.assertIs(maps,p.maps)

    def test_windows_fallback(self):
        a,b=MagicMock(),MagicMock()
        a.read.return_value=True,np.zeros((480,640,3),np.uint8)
        b.read.return_value=True,np.zeros((720,1280,3),np.uint8)
        with patch('energy_aim.app.sys.platform','win32'),patch.object(cv2,'VideoCapture',side_effect=[a,b]):
            cap,frame=open_source(1,True,(1280,720),False)
        self.assertIs(cap,b)
        self.assertTrue(a.release.called)
        b.read.assert_called_once()

    def test_reject_unrelated_model(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'test.onnx'
            f.write_bytes(b'wrong model')
            with self.assertRaisesRegex(ValueError,'bundled'):
                PortableProposals(f)._load()

    def test_release_review_trace(self):
        root=PROFILE.parents[1]/'releases'/'dcxw100'
        review=json.loads((root/'audit.json').read_text())
        self.assertEqual(len(review['views']),50)
        self.assertEqual(sum(v['included'] for v in review['views']),47)
        all_test=[]
        for fold in review['folds']:
            self.assertFalse(set(fold['test']) & set(fold['excluded_train']))
            all_test+=fold['test']
        self.assertEqual(all_test,[x['name'] for x in review['views']])

    def test_compare_dnn(self):
        from tools.compare_lights import sample, WEIGHTS
        image, _=sample(202712,'simple')
        a=OnnxProposals(WEIGHTS)(image)
        b=PortableProposals(WEIGHTS)(image)
        self.assertGreater(len(a),0)
        np.testing.assert_allclose([x.xyxy for x in a],[x.xyxy for x in b],rtol=0,atol=.25)
