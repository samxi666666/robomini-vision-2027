"""YOLO proposes complete rune plates; traditional CV refines lamp geometry.

A proposal must enclose a complete physical plate, not just its lit pixels.
ROIs are padded on each side, clipped to the image and NEVER resized. All
returned points use original-image coordinates. YOLO and geometry confidence
have different meanings; Detection.confidence remains the CV geometry score.

This module does not train or download weights. Ultralytics is imported only
when an UltralyticsProposals instance is first called with a frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence
import math

import cv2
import numpy as np

from .detector import Detection, Detector, annotate as annotate_geometry
from .partial_detection import detect_partial_pending
from .roi_recovery import recover_lamps
from .sector_check import proposal_view, sector_lamps


@dataclass(frozen=True)
class Proposal:
    """Complete plate box in original-image xyxy coordinates, before padding."""
    xyxy: tuple[float, float, float, float]
    confidence: float
    class_name: str


def _classes(value: Sequence[str]) -> tuple[str, ...]:
    result = (value,) if isinstance(value, str) else tuple(value)
    if not result or any(not isinstance(v, str) or not v.strip() for v in result):
        raise ValueError("classes must contain one or more nonempty class names")
    return tuple(dict.fromkeys(result))


def _numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


class UltralyticsProposals:
    """Local trained detection weights, with an explicit target-class allowlist.

    No package import or model load occurs during construction. Missing local
    files fail immediately; a stock COCO model fails on its missing rune_plate
    class rather than silently treating people/balls as rune plates.
    """
    def __init__(self, weights: str | Path, classes: Sequence[str] = ("rune_plate",),
                 conf: float = .25, imgsz: int = 640, device=None):
        if weights is None:
            raise ValueError("Provide an existing local trained weights path")
        self.weights = Path(weights).expanduser().resolve()
        if not self.weights.exists():
            raise FileNotFoundError(
                f"Local trained weights do not exist: {self.weights}. "
                "Automatic model downloads are disabled by this adapter.")
        if not self.weights.is_file():
            raise ValueError("weights must name an existing local model file")
        if self.weights.suffix.lower() not in {".pt", ".onnx", ".engine", ".torchscript"}:
            raise ValueError("Use a local .pt/.onnx/.engine/.torchscript detection model")
        if not math.isfinite(float(conf)) or not 0 < float(conf) <= 1:
            raise ValueError("conf must be in (0, 1]")
        if not isinstance(imgsz, int) or isinstance(imgsz, bool) or imgsz <= 0:
            raise ValueError("imgsz must be a positive integer")
        self.classes = _classes(classes)
        self.conf = float(conf)
        self.imgsz = imgsz
        self.device = device
        self._model = None
        self._names: dict[int, str] = {}
        self._class_ids: list[int] = []

    def _load(self):
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "YOLO backend needs the optional ultralytics package; "
                "install the project's YOLO requirements first.") from exc
        model = YOLO(str(self.weights), task="detect")
        raw_names = model.names
        names = ({int(k): str(v) for k, v in raw_names.items()}
                 if isinstance(raw_names, dict)
                 else {i: str(v) for i, v in enumerate(raw_names)})
        missing = set(self.classes).difference(names.values())
        if missing:
            raise ValueError(
                f"Model lacks requested classes {sorted(missing)}; "
                f"available classes: {sorted(set(names.values()))}. "
                "Use your trained rune-plate weights and matching class names.")
        self._names = names
        self._class_ids = [i for i, name in names.items() if name in self.classes]
        self._model = model

    def __call__(self, frame: np.ndarray) -> list[Proposal]:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be a BGR HxWx3 image")
        self._load()
        options = dict(source=frame, conf=self.conf, imgsz=self.imgsz,
                       classes=self._class_ids, verbose=False, rect=False)
        if self.device is not None:
            options["device"] = self.device
        # Ultralytics accepts BGR NumPy frames. boxes.xyxy is already mapped
        # from its internal letterbox back into the original source image.
        results = self._model.predict(**options)
        if not results:
            return []
        if len(results) != 1:
            raise RuntimeError("Expected one result for one source image")
        boxes = results[0].boxes
        if boxes is None:
            return []
        xyxy = _numpy(boxes.xyxy).reshape(-1, 4)
        confidence = _numpy(boxes.conf).reshape(-1)
        class_ids = _numpy(boxes.cls).reshape(-1)
        proposals = []
        for box, score, class_id in zip(xyxy, confidence, class_ids):
            name = self._names.get(int(class_id), "")
            if name not in self.classes or not np.isfinite(score) or score < self.conf:
                continue
            if not np.all(np.isfinite(box)):
                continue
            proposals.append(Proposal(tuple(float(x) for x in box), float(score), name))
        return proposals


class HybridDetector:
    """Callable proposals + full-resolution classical refinement.

    No proposals means no detections; there is no automatic full-frame fallback.
    `padding=.2` adds 20% of the proposed width/height to EACH side. The
    `proposal_provider(frame)` callback returns Proposal instances. For tests or
    another detector framework, inject a callback without installing YOLO.
    """
    def __init__(self, color: str = "blue", *,
                 proposal_provider: Callable[[np.ndarray], Iterable[Proposal]],
                 padding: float = .2, classes: Sequence[str] = ("rune_plate",),
                 adaptive_roi: bool = True, sector_check: bool = True):
        if not callable(proposal_provider):
            raise TypeError("proposal_provider must be callable")
        if not math.isfinite(float(padding)) or float(padding) < 0:
            raise ValueError("padding must be finite and nonnegative")
        self.color = color
        self.proposal_provider = proposal_provider
        self.padding = float(padding)
        self.classes = _classes(classes)
        self.refiner = Detector(color)
        self.adaptive_roi = adaptive_roi
        self.sector_check = bool(adaptive_roi and sector_check)
        self.view_mode = "raw"
        self.sector_count = self.pair_vetoes = 0
        self.recovered_count = 0
        self.last_rois: list[tuple[int, int, int, int]] = []
        self.last_roi_proposals: list[Proposal] = []

    @staticmethod
    def _complete_lamps(detection: Detection, mask: np.ndarray) -> bool:
        """Abstain on crop-truncated lamps or an incomplete target footprint.

        Requiring room for all four arms also prevents a cropped pending cross
        from being reclassified as an activated two-lamp pattern. The plate-box
        annotation contract leaves that room, including for activated targets.
        """
        h, w = mask.shape
        center = np.asarray(detection.center, dtype=float)
        lights = np.asarray(detection.light_centers, dtype=float)
        if not np.all(np.isfinite(lights)) or not np.all(np.isfinite(center)):
            return False
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if count <= 1:
            return False
        half_extent = 0.
        for point in lights:
            distances = np.linalg.norm(centers[1:] - point, axis=1)
            k = int(np.argmin(distances)) + 1
            if distances[k - 1] > 3.:
                return False
            x, y, bw, bh, _ = stats[k]
            if x <= 0 or y <= 0 or x + bw >= w or y + bh >= h:
                return False
            half_extent = max(half_extent, .5 * math.hypot(float(bw), float(bh)))
        radius = float(np.max(np.linalg.norm(lights - center, axis=1)))
        margin = min(center[0], center[1], w - 1 - center[0], h - 1 - center[1])
        return margin >= radius + half_extent + 1.

    @staticmethod
    def _same_target(a: Detection, b: Detection) -> bool:
        ra = float(np.max(np.linalg.norm(a.light_centers - a.center, axis=1)))
        rb = float(np.max(np.linalg.norm(b.light_centers - b.center, axis=1)))
        radius = min(ra, rb)
        if min(ra, rb) / max(ra, rb, 1.) < .60:
            return False
        if float(np.linalg.norm(a.center - b.center)) > max(2., .18 * radius):
            return False
        distances = np.linalg.norm(a.light_centers[:, None, :] - b.light_centers[None, :, :], axis=2)
        tolerance = max(2., .15 * radius)
        # At least two actual lamps must match, not merely overlapping boxes.
        return (np.count_nonzero(np.min(distances, axis=1) <= tolerance) >= 2
                and np.count_nonzero(np.min(distances, axis=0) <= tolerance) >= 2)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be a BGR HxWx3 image")
        self.recovered_count = 0
        self.last_rois = []
        self.last_roi_proposals = []
        h, w = frame.shape[:2]
        candidates = []
        self.sector_count = self.pair_vetoes = 0
        view, self.view_mode = proposal_view(frame) if self.sector_check else (frame, 'raw')
        for proposal in self.proposal_provider(view):
            if not isinstance(proposal, Proposal):
                raise TypeError("proposal_provider must yield Proposal instances")
            if proposal.class_name not in self.classes:
                continue
            box = np.asarray(proposal.xyxy, dtype=float)
            if box.shape != (4,) or not np.all(np.isfinite(box)):
                continue
            if not math.isfinite(float(proposal.confidence)) or not 0 <= proposal.confidence <= 1:
                continue
            x1, y1, x2, y2 = box
            bw, bh = x2 - x1, y2 - y1
            if bw <= 0 or bh <= 0:
                continue
            left = max(0, min(w, int(math.floor(x1 - self.padding * bw))))
            top = max(0, min(h, int(math.floor(y1 - self.padding * bh))))
            right = max(0, min(w, int(math.ceil(x2 + self.padding * bw))))
            bottom = max(0, min(h, int(math.ceil(y2 + self.padding * bh))))
            if right - left < 8 or bottom - top < 8:
                continue
            roi = frame[top:bottom, left:right]
            self.last_rois.append((left, top, right, bottom))
            self.last_roi_proposals.append(proposal)
            refined = self.refiner.detect(roi)
            offset = np.array([left, top], dtype=float)
            proposal_center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
            centered_standard = any(
                detection.state in ('pending', 'activated') and detection.confidence >= .8
                and np.linalg.norm(detection.center + offset - proposal_center)
                    <= max(3., .12 * min(bw, bh))
                for detection in refined)
            # A coherent standard plate at its own proposal center already
            # suppresses same-center three-lamp hypotheses. Avoid that repeated
            # combinatorial work, but keep searching when a background pair has
            # been misassembled away from the proposed plate's center.
            if not centered_standard:
                refined += detect_partial_pending(roi, self.refiner, refined)
            before = len(candidates)
            for detection in refined:
                if not self._complete_lamps(detection, self.refiner.last_mask):
                    continue
                center = detection.center + offset
                # Padding may contain a neighbor; it does not grant that
                # neighbor its own proposal or ownership of this plate box.
                if not x1 <= center[0] <= x2 or not y1 <= center[1] <= y2:
                    continue
                candidates.append(Detection(detection.state, center,
                    detection.light_centers + offset, detection.confidence))
            if self.adaptive_roi and len(candidates) == before and proposal.confidence >= .35:
                extra = recover_lamps(roi, self.color, proposal_center - offset, min(bw, bh), self.refiner)
                if extra is not None:
                    candidates.append(Detection(extra.state, extra.center + offset,
                                                extra.light_centers + offset, extra.confidence))
                    self.recovered_count += 1
            if (self.view_mode != 'raw' and proposal.confidence >= .35
                    and min(bw,bh) >= .65*max(bw,bh)):
                # Compare only observations belonging to this specific proposal.
                local = candidates[before:]
                if any(d.state == 'pending' for d in local):
                    continue
                extra, veto = sector_lamps(roi,self.color,proposal_center-offset,min(bw,bh))
                if veto:
                    self.pair_vetoes += sum(d.state=='activated' for d in local)
                    candidates[before:] = [d for d in local if d.state != 'activated']
                if extra is not None and (extra.state=='pending' or not local):
                    candidates[before:] = [Detection(extra.state,extra.center+offset,
                                                      extra.light_centers+offset,extra.confidence)]
                    self.sector_count += 1
        # Do not suppress proposal boxes using IoU: overlapping padded boxes can
        # contain separate neighboring plates. Deduplicate the refined lamps.
        results: list[Detection] = []
        candidates.sort(key=lambda d: (len(d.light_centers), d.confidence), reverse=True)
        for detection in candidates:
            if not any(self._same_target(detection, old) for old in results):
                results.append(detection)
        return sorted(results, key=lambda d: (d.center[0], d.center[1]))

    def annotate(self, frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
        result = frame.copy()
        for i, (left, top, right, bottom) in enumerate(self.last_rois):
            cv2.rectangle(result, (left, top), (right - 1, bottom - 1), (180, 140, 70), 1)
            cv2.putText(result, f"ROI {i + 1}", (left + 3, max(14, top + 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, .45, (180, 140, 70), 1, cv2.LINE_AA)
        return annotate_geometry(result, detections)
