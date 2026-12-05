"""CPU-only ONNX Runtime proposals for the standard raw YOLO11 detect export.

No torch or Ultralytics import is needed. Supported contract: one static float32
BCHW input, one decoded [1, 4+nc, anchors] xywh/class-score output (no objectness,
no embedded NMS). At 640 pixels and strides 8/16/32, anchors must be 8400.
All returned Proposal boxes are restored to the ORIGINAL BGR frame coordinates;
its camera intrinsics must therefore stay unchanged downstream.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .hybrid_detector import Proposal


@dataclass(frozen=True)
class LetterboxInfo:
    original_width: int
    original_height: int
    gain_x: float
    gain_y: float
    left: int
    top: int


def letterbox_bgr(frame: np.ndarray, imgsz: int):
    """Ultralytics-style square letterbox, RGB BCHW float32 in [0,1].

    Round resized dimensions before padding. Restore each axis using its actual
    rounded resize gain, matching the installed Ultralytics scale_boxes path.
    """
    if (frame is None or frame.ndim != 3 or frame.shape[2] != 3
            or frame.dtype != np.uint8 or min(frame.shape[:2]) < 1):
        raise ValueError('frame must be a nonempty uint8 BGR HxWx3 image')
    height, width = frame.shape[:2]
    ratio = min(imgsz / height, imgsz / width)
    resized_width = max(round(width * ratio), 1)
    resized_height = max(round(height * ratio), 1)
    dw, dh = (imgsz - resized_width) / 2, (imgsz - resized_height) / 2
    left, right = round(dw - .1), round(dw + .1)
    top, bottom = round(dh - .1), round(dh + .1)
    resized = frame if (resized_width, resized_height) == (width, height) else cv2.resize(
        frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    blob = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    blob /= 255.
    return blob, LetterboxInfo(width, height, resized_width / width,
                               resized_height / height, left, top)


def restore_xyxy(boxes, info: LetterboxInfo):
    boxes = np.asarray(boxes, dtype=np.float32).copy()
    boxes[:, (0, 2)] = (boxes[:, (0, 2)] - info.left) / info.gain_x
    boxes[:, (1, 3)] = (boxes[:, (1, 3)] - info.top) / info.gain_y
    boxes[:, (0, 2)] = np.clip(boxes[:, (0, 2)], 0, info.original_width)
    boxes[:, (1, 3)] = np.clip(boxes[:, (1, 3)], 0, info.original_height)
    return boxes


def _class_aware_nms(boxes, scores, class_ids, threshold=.7, max_detections=300):
    """NMS before original-frame clipping, as in the raw YOLO inference path."""
    order = np.argsort(-scores, kind='stable')
    keep = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while len(order) and len(keep) < max_detections:
        current = int(order[0])
        keep.append(current)
        rest = order[1:]
        if not len(rest):
            break
        lo = np.maximum(boxes[current, :2], boxes[rest, :2])
        hi = np.minimum(boxes[current, 2:], boxes[rest, 2:])
        extent = np.maximum(hi - lo, 0.)
        intersection = extent[:, 0] * extent[:, 1]
        union = area[current] + area[rest] - intersection
        overlap = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        suppress = (class_ids[rest] == class_ids[current]) & (overlap > threshold)
        order = rest[~suppress]
    return np.asarray(keep, dtype=np.int64)


def _names_from_metadata(session):
    try:
        raw = session.get_modelmeta().custom_metadata_map.get('names')
    except AttributeError as exc:
        raise ValueError('ONNX metadata.names is required') from exc
    if not isinstance(raw, str) or not raw:
        raise ValueError('ONNX metadata.names must contain the exported class-name mapping')
    try:
        parsed = ast.literal_eval(raw)
    except (ValueError, SyntaxError) as exc:
        raise ValueError('ONNX metadata.names is not a safe literal mapping') from exc
    if isinstance(parsed, (list, tuple)):
        parsed = dict(enumerate(parsed))
    if not isinstance(parsed, dict) or not parsed:
        raise ValueError('ONNX metadata.names must be a nonempty dict/list')
    try:
        names = {int(key): value for key, value in parsed.items()}
    except (ValueError, TypeError) as exc:
        raise ValueError('ONNX class IDs must be contiguous integers from zero') from exc
    if len(names) != len(parsed) or set(names) != set(range(len(names))):
        raise ValueError('ONNX class IDs must be contiguous integers from zero')
    if any(not isinstance(name, str) or not name.strip() for name in names.values()):
        raise ValueError('ONNX class names must be nonempty strings')
    if len(set(names.values())) != len(names):
        raise ValueError('ONNX class names must be unique')
    if 'rune_plate' not in names.values():
        raise ValueError('ONNX model lacks rune_plate; use local task-trained weights, not COCO')
    return names


def _static_shape(node, expected, description):
    shape = list(node.shape)
    if (len(shape) != len(expected)
            or any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in shape)
            or shape != list(expected)):
        raise ValueError(f'{description} must have static shape {list(expected)}, got {shape}')
    if node.type != 'tensor(float)':
        raise ValueError(f'{description} must be float32 tensor(float), got {node.type}')


class OnnxProposals:
    """Existing local ONNX, exact class allowlist, lazily loaded CPU runtime.

    `session=` is a test seam. It must implement the usual ONNX Runtime session
    interface; it is not constructed or read until first inference.
    """
    def __init__(self, weights: str | Path, classes: Sequence[str] = ('rune_plate',),
                 conf: float = .25, imgsz: int = 640, device=None, *, session=None):
        if weights is None:
            raise ValueError('Provide an existing local task-trained ONNX path')
        self.weights = Path(weights).expanduser().resolve()
        if not self.weights.exists():
            raise FileNotFoundError(f'Local ONNX weights do not exist: {self.weights}; no automatic download')
        if not self.weights.is_file() or self.weights.suffix.lower() != '.onnx':
            raise ValueError('weights must name an existing local .onnx file')
        if device not in (None, 'cpu'):
            raise ValueError('ONNX backend supports only device=cpu or None')
        if not math.isfinite(float(conf)) or not 0 < float(conf) <= 1:
            raise ValueError('conf must be in (0, 1]')
        if not isinstance(imgsz, int) or isinstance(imgsz, bool) or imgsz <= 0 or imgsz % 32:
            raise ValueError('imgsz must be a positive multiple of 32 matching the static model')
        classes = (classes,) if isinstance(classes, str) else tuple(classes)
        if not classes or any(not isinstance(name, str) or not name.strip() for name in classes):
            raise ValueError('classes must contain nonempty exact model class names')
        self.classes = tuple(dict.fromkeys(classes))
        self.conf, self.imgsz, self.device = float(conf), imgsz, device
        self._pending_session = session
        self._session = None
        self._names = {}
        self._allowed_ids = np.empty(0, dtype=np.int64)
        self._input_name = self._output_name = None
        self._output_shape = None

    def _load(self):
        if self._session is not None:
            return
        session = self._pending_session
        if session is None:
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise RuntimeError('ONNX backend needs the optional onnxruntime package; no automatic installation') from exc
            ort.disable_telemetry_events()
            options = ort.SessionOptions()
            # Leave CPU time for Gazebo/ROS in the existing small virtual machine.
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(str(self.weights), sess_options=options,
                                           providers=['CPUExecutionProvider'])
        if hasattr(session, 'get_providers') and 'CPUExecutionProvider' not in session.get_providers():
            raise ValueError('ONNX session must support CPUExecutionProvider')
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError('Expected one image input and one raw detection output')
        names = _names_from_metadata(session)
        missing = set(self.classes).difference(names.values())
        if missing:
            raise ValueError(f'ONNX model lacks requested exact classes: {sorted(missing)}')
        _static_shape(inputs[0], (1, 3, self.imgsz, self.imgsz), 'ONNX input')
        anchors = sum((self.imgsz // stride) ** 2 for stride in (8, 16, 32))
        output_shape = (1, 4 + len(names), anchors)
        _static_shape(outputs[0], output_shape, 'ONNX raw detect output')
        self._names = names
        self._allowed_ids = np.array([key for key, name in names.items() if name in self.classes])
        self._input_name, self._output_name = inputs[0].name, outputs[0].name
        self._output_shape = output_shape
        self._session = session
        self._pending_session = None

    def __call__(self, frame: np.ndarray) -> list[Proposal]:
        blob, transform = letterbox_bgr(frame, self.imgsz)
        self._load()
        outputs = self._session.run([self._output_name], {self._input_name: blob})
        if len(outputs) != 1:
            raise ValueError('Expected one raw ONNX detection output')
        prediction = np.asarray(outputs[0])
        if prediction.shape != self._output_shape or prediction.dtype != np.float32:
            raise ValueError(f'Runtime ONNX output must be float32 {self._output_shape}, got {prediction.shape}/{prediction.dtype}')
        raw = prediction[0].T
        class_ids = np.argmax(raw[:, 4:], axis=1)
        scores = raw[np.arange(len(raw)), 4 + class_ids]
        valid = (np.isfinite(raw).all(axis=1) & (raw[:, 2] > 0) & (raw[:, 3] > 0)
                 & (scores > self.conf) & (scores <= 1.) & np.isin(class_ids, self._allowed_ids))
        raw, scores, class_ids = raw[valid], scores[valid], class_ids[valid]
        if not len(raw):
            return []
        boxes = np.column_stack((raw[:, :2] - raw[:, 2:4] / 2,
                                 raw[:, :2] + raw[:, 2:4] / 2))
        keep = _class_aware_nms(boxes, scores, class_ids, threshold=.7)
        restored = restore_xyxy(boxes[keep], transform)
        proposals = []
        for index, box in zip(keep, restored):
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            proposals.append(Proposal(tuple(float(value) for value in box), float(scores[index]),
                                      self._names[int(class_ids[index])]))
        return proposals
