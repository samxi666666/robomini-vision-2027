"""Image-only lamp validation for low-light and noisy crops.

An axial circular moment proposes an orientation, never a lamp. A state
requires support from separate measured pixel groups in the original crop.
"""

import math
import cv2
import numpy as np

from .detector import Detection, _ordered


def proposal_view(frame):
    """One YOLO call. Avoid changing clear frames or rescaling ROI coordinates."""
    h, w = frame.shape[:2]
    if min(h, w) < 128:
        return frame, "raw"
    # Use contiguous strips to avoid turning long edges into apparent noise.
    strips = np.concatenate(
        [frame[i : i + 12, :, 1] for i in (h // 5, h // 2, 4 * h // 5)]
    )
    deviation = cv2.absdiff(strips, cv2.medianBlur(strips, 3))
    if cv2.mean(deviation)[0] >= 4.0:
        return cv2.GaussianBlur(cv2.medianBlur(frame, 3), (7, 7), 1.25), "denoise"
    high = float(np.percentile(strips[:, ::5], 97))
    if 24 <= high <= 92:
        return cv2.convertScaleAbs(frame, alpha=min(2.6, 190.0 / high)), "gain"
    return frame, "raw"


def sector_lamps(roi, color, center, size):
    """Return a supported observation and a veto against premature two-light labels."""
    h, w = roi.shape[:2]
    cx, cy = center
    if not 38 <= size <= 500 or min(cx, cy, w - 1 - cx, h - 1 - cy) < 0.43 * size:
        return None, False
    # Limit the cost of the angular scan to the expected lamp footprint.
    half = int(math.ceil(0.43 * size))
    x0, y0 = max(0, int(cx) - half), max(0, int(cy) - half)
    part = roi[y0 : int(cy) + half + 1, x0 : int(cx) + half + 1]
    sigma = max(1.0, min(3.0, size * 0.016))
    smooth = cv2.GaussianBlur(cv2.medianBlur(part, 3), (0, 0), sigma)
    b, g, r = cv2.split(smooth.astype(np.float32))
    if color == "red":
        b, r = r, b
    # Also retain cyan highlights when blue and green clip together.
    value = np.minimum(b - r, (b - g) * 1.6 + 0.60 * (b - r))
    yy, xx = np.indices(value.shape, dtype=np.float32)
    xx += x0 - cx
    yy += y0 - cy
    r2 = (xx * xx + yy * yy) / (size * size)
    annulus = (r2 >= 0.115**2) & (r2 <= 0.38**2)
    peak = float(np.percentile(value[annulus], 96))
    noise = float(np.median(np.abs(value[annulus] - np.median(value[annulus]))))
    if peak < max(21.0, 2.2 * noise):
        return None, False
    keep = annulus & (value > max(14.0, peak * 0.31))
    if keep.sum() < 0.008 * size**2:
        return None, False
    x, y = xx[keep], yy[keep]
    weights = np.minimum(value[keep], peak * 1.15)
    # cos(4a) and sin(4a) agree for four radial arms spaced 90 degrees apart.
    norm = x * x + y * y
    c2, s2 = (x * x - y * y) / norm, 2 * x * y / norm
    u, v = np.dot(weights, c2 * c2 - s2 * s2), np.dot(weights, 2 * c2 * s2)
    strength = math.hypot(u, v) / weights.sum()
    if strength < 0.23:
        return None, False
    theta = math.atan2(v, u) * 0.25
    a, b = math.cos(theta), math.sin(theta)
    coord = np.array([a * x + b * y, -b * x + a * y])
    hits = {}
    mass = []
    for j, (along, across) in enumerate(
        (
            (coord[0], coord[1]),
            (coord[1], -coord[0]),
            (-coord[0], -coord[1]),
            (-coord[1], coord[0]),
        )
    ):
        inside = (
            (along > 0.12 * size)
            & (np.abs(across) < 0.11 * size)
            & (along > 1.32 * np.abs(across))
        )
        wt = weights[inside]
        energy = float(wt.sum()) / (size * size * peak)
        mass.append(energy)
        if energy < 0.004 or wt.size < 0.005 * size**2:
            continue
        # Trim the extreme tips to limit the influence of isolated streaks.
        lo, hi = np.percentile(along[inside], (8, 92))
        if (hi - lo) < 0.061 * size:
            continue
        tip_band = inside & (along >= lo) & (along <= hi)
        if not tip_band.any():
            continue
        xy = np.column_stack((x[tip_band], y[tip_band]))
        hits[j] = center + np.average(xy, axis=0, weights=weights[tip_band])
    veto = sum(m > 0.003 for m in mass) >= 3
    if len(hits) not in (2, 4):
        return None, veto
    if len(hits) == 2:
        j, k = hits
        if k - j != 2 or veto or min(mass[j], mass[k]) < 0.30 * max(mass):
            return None, veto
        if max(mass[(j + 1) % 4], mass[(k + 1) % 4]) > 0.002:
            return None, True
    points = np.array(list(hits.values()))
    mid = points.mean(axis=0)
    radius = np.linalg.norm(points - mid, axis=1)
    if (
        np.linalg.norm(mid - center) > 0.075 * size
        or radius.min() < 0.16 * size
        or radius.max() > 0.322 * size
        or radius.min() < 0.66 * radius.max()
    ):
        return None, veto
    if len(hits) == 4:
        p, q = points[0] - points[2], points[1] - points[3]
        err = np.linalg.norm(points[0] + points[2] - 2 * mid) / radius.mean()
        if err > 0.35 or abs(p @ q) > 0.30 * np.linalg.norm(p) * np.linalg.norm(q):
            return None, True
        return Detection(
            "pending", mid, _ordered(points, mid), min(0.90, 0.79 + 0.14 * strength)
        ), True
    # Adjacent lamps can straddle the centre of an inaccurate box. Reject
    # pairs of elongated blobs with incompatible principal axes.
    dx, dy = points[0] - mid
    axis = (dx * xx + dy * yy) / radius[0]
    cross = (dy * xx - dx * yy) / radius[0]
    hub = r2 < 0.085**2
    if np.mean(value[hub]) > 0.44 * peak:
        return None, True
    axes = []
    for sign in (-1, 1):
        patch = (np.abs(axis - sign * radius[0]) < 0.14 * size) & (
            np.abs(cross) < 0.135 * size
        )
        use = patch & (value > 0.48 * peak)
        if use.sum() < 8:
            return None, False
        coords = np.column_stack([axis[use], cross[use]])
        cov = np.cov(coords.T, aweights=value[use])
        vals, vec = np.linalg.eigh(cov)
        if vals[1] > 1.8 * vals[0]:
            axes.append(vec[:, 1])
        # Colour occlusion near either perpendicular arm makes the
        # distinction between two and four lamps unobservable.
        side = (np.abs(cross - sign * radius[0]) < 0.080 * size) & (
            np.abs(axis) < 0.060 * size
        )
        if (value[side] < -35.0).mean() > 0.55:
            return None, True
    if len(axes) == 2 and abs(axes[0] @ axes[1]) < 0.55:
        return None, True
    return Detection("activated", mid, _ordered(points, mid), 0.70), False
