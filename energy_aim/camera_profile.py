"""Measured camera geometry for optional preview correction. No ROS imports."""
import hashlib
from pathlib import Path
import cv2
import numpy as np

from .hybrid_detector import HybridDetector
from .onnx_detector import OnnxProposals

MODEL_HASH = '594d8603adaa81660b41d33ed32b2b282f5c86406cb52277f12e8022bbe68921'


class CameraProfile:
    def __init__(self, profile):
        self.size = tuple(profile['image_size'])
        if len(self.size)!=2 or any(type(n) is not int or n<=0 for n in self.size):
            raise ValueError('Invalid profile image_size')
        self.k = np.asarray(profile['K'], dtype=np.float64)
        self.dist = np.asarray(profile['dist'], dtype=np.float64)
        if (self.k.shape != (3,3) or self.dist.shape != (5,) or
            not np.isfinite(self.k).all() or not np.isfinite(self.dist).all() or
            not np.array_equal(self.k[2], [0.,0.,1.]) or
            self.k[0,0]<=0 or self.k[1,1]<=0 or
            not 0<=self.k[0,2]<self.size[0] or not 0<=self.k[1,2]<self.size[1]):
            raise ValueError('Invalid 3x3 camera matrix or five distortion coefficients')
        self.maps = None

    def correct(self, frame):
        if frame.shape[1::-1]!=self.size:
            raise ValueError('Correction requires the original calibrated image size')
        if self.maps is None:
            self.maps=cv2.initUndistortRectifyMap(self.k,self.dist,None,self.k,self.size,cv2.CV_16SC2)
        return cv2.remap(frame,*self.maps,cv2.INTER_LINEAR)


class _DNN:
    """Run the exact bundled single-class export with OpenCV CPU."""
    def __init__(self, path):
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=MODEL_HASH:
            raise ValueError('The portable engine accepts only the bundled YOLO export')
        self.net=cv2.dnn.readNetFromONNX(np.frombuffer(raw,dtype=np.uint8))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def run(self, outputs, inputs):
        self.net.setInput(inputs['images'])
        return [self.net.forward()]


class PortableProposals(OnnxProposals):
    """Keep letterboxing, NMS, box inversion and ROI processing identical."""
    def _load(self):
        if self._session is not None:
            return
        if self.imgsz != 640 or self.classes != ('rune_plate',):
            raise ValueError('Portable export requires 640 and rune_plate')
        self._session = _DNN(self.weights)
        self._input_name = 'images'
        self._output_name = 'output0'
        self._names = {0:'rune_plate'}
        self._allowed_ids = np.array([0])
        self._output_shape = (1,5,8400)


def portable_detector(args):
    if args.detector!='yolo-roi':
        raise ValueError('OpenCV DNN is only for YOLO ROI mode')
    names=tuple(x.strip() for x in args.yolo_classes.split(',') if x.strip())
    provider=PortableProposals(args.yolo_weights, classes=names, conf=args.yolo_conf,
                               imgsz=args.yolo_imgsz,device=args.yolo_device)
    return HybridDetector(args.color,proposal_provider=provider,padding=args.roi_padding,
                          classes=names,adaptive_roi=not args.classic_roi)
