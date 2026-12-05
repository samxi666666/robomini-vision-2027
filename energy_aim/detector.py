"""Geometric baseline for separated, radial light bars.

This is an untrained HSV baseline, not a validated detector for the official camera.
It assumes approximately frontal targets with four equal arms. No dark targets are
inferred. Thresholds and accepted perspective range require real-video tuning.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
import cv2
import numpy as np


@dataclass
class Detection:
    state: str
    center: np.ndarray
    light_centers: np.ndarray
    confidence: float


@dataclass
class _Bar:
    center: np.ndarray
    axis: np.ndarray
    length: float
    width: float


@dataclass
class _Pair:
    ids: tuple[int, int]
    center: np.ndarray
    axis: np.ndarray
    radius: float
    quality: float


def _ordered(points: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Clockwise in image coordinates, starting after the upward direction.

    The fourfold pattern cannot distinguish physical local axes. Its ordering has
    a 90 degree ambiguity, which must not be interpreted as a fully identified roll.
    """
    offset = points - center
    angle = (np.arctan2(offset[:, 1], offset[:, 0]) + np.pi / 2) % (2 * np.pi)
    return points[np.argsort(angle)]


class Detector:
    def __init__(self, color: str = "blue", *, min_area: float = 8.0,
                 min_saturation: int = 90, min_value: int = 100):
        if color not in {"red", "blue"}:
            raise ValueError("color must be red or blue")
        self.color = color
        self.min_area = float(min_area)
        self.min_saturation = int(min_saturation)
        self.min_value = int(min_value)
        self.last_mask: np.ndarray | None = None

    def _bars(self, frame: np.ndarray) -> list[_Bar]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        s, v = self.min_saturation, self.min_value
        if self.color == "blue":
            mask = cv2.inRange(hsv, (95, s, v), (135, 255, 255))
        else:
            mask = cv2.bitwise_or(cv2.inRange(hsv, (0, s, v), (12, 255, 255)),
                                  cv2.inRange(hsv, (168, s, v), (179, 255, 255)))
        # No large dilation: joining disconnected arms destroys the geometry.
        self.last_mask = mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bars = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue
            (cx, cy), (w, h), _ = cv2.minAreaRect(contour)
            short, long = min(w, h), max(w, h)
            # Official bars are 41 x 20 mm, only 2.05:1 when front-facing.
            # Moderate camera pitch and pixel quantization shorten that ratio.
            if short < 1 or long < 4 or not 1.4 <= long / short <= 10:
                continue
            if area / max(w * h, 1) < 0.60:
                continue
            box = cv2.boxPoints(cv2.minAreaRect(contour))
            edges = np.roll(box, -1, axis=0) - box
            axis = edges[np.argmax(np.linalg.norm(edges, axis=1))].astype(float)
            axis /= np.linalg.norm(axis)
            bars.append(_Bar(np.array([cx, cy], dtype=float), axis, long, short))
        # Bound pathological clutter cost. Large bars are usually more useful.
        return sorted(bars, key=lambda b: b.length * b.width, reverse=True)[:80]

    @staticmethod
    def _pairs(bars: list[_Bar]) -> list[_Pair]:
        pairs = []
        alignment = math.cos(math.radians(18))
        for i, j in combinations(range(len(bars)), 2):
            a, b = bars[i], bars[j]
            if min(a.length, b.length) / max(a.length, b.length) < 0.62:
                continue
            if min(a.width, b.width) / max(a.width, b.width) < 0.45:
                continue
            delta = b.center - a.center
            distance = float(np.linalg.norm(delta))
            avg_len = (a.length + b.length) / 2
            if not 1.5 <= distance / avg_len <= 5.5:
                continue
            direction = delta / distance
            # Both bars must point toward the same candidate target center.
            qa, qb = abs(float(a.axis @ direction)), abs(float(b.axis @ direction))
            if min(qa, qb) < alignment:
                continue
            pairs.append(_Pair((i, j), (a.center + b.center) / 2,
                               direction, distance / 2, (qa + qb) / 2))
        return pairs

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be a BGR HxWx3 image")
        bars = self._bars(frame)
        pairs = self._pairs(bars)
        crosses = []
        for p, q in combinations(pairs, 2):
            ids = set(p.ids + q.ids)
            if len(ids) != 4:
                continue
            radius = (p.radius + q.radius) / 2
            offset = float(np.linalg.norm(p.center - q.center)) / radius
            orthogonal = abs(float(p.axis @ q.axis))
            ratio = min(p.radius, q.radius) / max(p.radius, q.radius)
            if offset > 0.22 or orthogonal > 0.32 or ratio < 0.72:
                continue
            lengths = [bars[k].length for k in ids]
            if min(lengths) / max(lengths) < 0.60:
                continue
            # Under perspective the projected midpoints of opposite bars are
            # not the target center. The intersection of their two lines is.
            lines = np.column_stack([p.axis, -q.axis])
            if abs(float(np.linalg.det(lines))) < 0.1:
                continue
            along = np.linalg.solve(lines, q.center - p.center)
            center = p.center + along[0] * p.axis
            quality = float(np.clip(1 - 0.7 * offset - 0.3 * orthogonal
                                    - 0.3 * (1 - ratio), 0, 1))
            crosses.append((quality, ids, center))
        used: set[int] = set()
        results = []
        for quality, ids, center in sorted(crosses, key=lambda x: x[0], reverse=True):
            if used & ids:
                continue
            points = np.array([bars[k].center for k in sorted(ids)])
            results.append(Detection("pending", center, _ordered(points, center), quality))
            used.update(ids)
        for pair in sorted(pairs, key=lambda p: p.quality, reverse=True):
            if used.intersection(pair.ids):
                continue
            # A third nearby arm means an ambiguous/incomplete cross; abstain.
            extra = False
            for k, bar in enumerate(bars):
                if k in pair.ids:
                    continue
                delta = bar.center - pair.center
                r = float(np.linalg.norm(delta))
                if 0.60 * pair.radius < r < 1.45 * pair.radius:
                    if abs(float(bar.axis @ (delta / r))) > 0.86:
                        extra = True
                        break
            if extra:
                continue
            points = np.array([bars[k].center for k in pair.ids])
            results.append(Detection("activated", pair.center, _ordered(points, pair.center),
                                     min(pair.quality * 0.85, 0.85)))
            used.update(pair.ids)
        return sorted(results, key=lambda d: (d.center[0], d.center[1]))

    def annotate(self, frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
        return annotate(frame, detections)


def annotate(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    result = frame.copy()
    for det in detections:
        color = (0, 230, 255) if det.state in {"pending", "partial_pending"} else (80, 220, 80)
        c = tuple(np.rint(det.center).astype(int))
        radius = max(12, int(np.max(np.linalg.norm(det.light_centers - det.center, axis=1))) + 12)
        cv2.circle(result, c, radius, color, 1, cv2.LINE_AA)
        cv2.drawMarker(result, c, color, cv2.MARKER_CROSS, 12, 1)
        for p in det.light_centers:
            cv2.circle(result, tuple(np.rint(p).astype(int)), 3, color, -1)
        label = f"{det.state.upper()} {det.confidence:.2f}"
        cv2.putText(result, label, (max(0, c[0] - radius), max(16, c[1] - radius - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
    return result
