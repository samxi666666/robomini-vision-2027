"""Conservative second pass on degraded lamp crops only. No temporal state."""
from itertools import combinations

import cv2
import numpy as np

from .detector import Detection, _ordered


def contrast_mask(roi, color):
    """Estimate local chroma after removing impulse noise and neutral glare."""
    clean = cv2.medianBlur(roi, 3)
    b, g, r = cv2.split(cv2.GaussianBlur(clean, (7, 7), 1.35).astype(np.float32))
    if color == 'red':
        b, r = r, b
    value = np.minimum(b - r, 1.7 * (b - g) + .22 * (b - r))
    # Measure degradation away from boundaries. Undisturbed, saturated renders
    # stay on the normal HSV path, including genuine foreground occlusion.
    noise = cv2.mean(cv2.absdiff(roi, clean))[1]
    if noise < 3. and float(np.max(b)) > 165.:
        return None
    peak = float(np.percentile(value, 98.8))
    if peak < 30. or (noise < 3. and peak > 110.):
        return None
    threshold = max(28., min(133., .58 * peak))
    mask = (value >= threshold).astype(np.uint8) * 255
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))


def recover_lamps(roi, color, center, size, refiner):
    """Use measured components only. A complete cross needs two opposite pairs.

    The normal oriented-bar test takes priority for the two-lamp state.
    Under streak blur the bar axes become uncertain; only a consistent four-way
    arrangement yields a pending state. No inferred missing lights.
    """
    if size < 32 or min(roi.shape[:2]) < 16:
        return None
    mask = contrast_mask(roi, color)
    if mask is None:
        return None
    n, _, stats, pts = cv2.connectedComponentsWithStats(mask, connectivity=8)
    distance = np.linalg.norm(pts - center, axis=1)
    ids = [i for i in range(1, n)
           if .003 * size**2 <= stats[i, 4] <= .065 * size**2
           and .075 * size <= distance[i] <= .43 * size
           and max(stats[i, 2:4]) < .44 * size]
    if not 2 <= len(ids) <= 7:
        return None
    h, w = mask.shape
    def fits(c, rad, group):
        edge = min(c[0], c[1], w - 1 - c[0], h - 1 - c[1])
        return (np.linalg.norm(c-center) <= .14 * size and
                .155 * size <= rad <= .33 * size and
                edge >= rad + .5 * np.linalg.norm(stats[group, 2:4], axis=1).max() + 1)
    candidates = []
    for group in combinations(ids, 4):
        idx = list(group)
        area = stats[idx, 4]
        if area.min() < .43 * area.max():
            continue
        lights = pts[idx]
        c = lights.mean(axis=0)
        lights = _ordered(lights, c)
        diff = lights[:2] - lights[2:]
        norms = np.linalg.norm(diff, axis=1)
        rad = norms.mean() * .5
        if min(norms) < 1 or not fits(c, rad, idx):
            continue
        err = np.linalg.norm(lights[0] + lights[2] - 2*c) / rad
        dot = abs(float(diff[0] @ diff[1])) / norms.prod()
        ratio = norms.min() / norms.max()
        if err <= .165 and dot <= .22 and ratio >= .76:
            quality = float(min(.94, 1. - .68*err - .32*dot - .3*(1-ratio)))
            if quality >= .81:
                candidates.append(Detection('pending', c, lights, quality))
    if len(candidates) == 1:
        return candidates[0]
    if len(ids) == 2:
        # Only two unambiguous, oriented bars. Additional colored fragments
        # in the footprint are an abstention, never evidence for activation.
        pair = pts[ids]
        midpoint = pair.mean(axis=0)
        radius = np.linalg.norm(pair[0] - midpoint)
        if not fits(midpoint, radius, ids):
            return None
        distances = np.linalg.norm(pts - midpoint, axis=1)
        if any(.60 * radius < distances[i] < 1.40 * radius and
               stats[i, 4] > .0015 * size**2 for i in range(1, n) if i not in ids):
            return None
        clean = np.zeros_like(roi)
        clean[:, :, 0 if color == 'blue' else 2] = mask
        fitted = refiner.detect(clean)
        if len(fitted) == 1 and fitted[0].state == 'activated':
            d = fitted[0]
            rad = np.linalg.norm(d.light_centers[0] - d.center)
            if fits(d.center, rad, ids) and np.max(np.min(
                    np.linalg.norm(d.light_centers[:, None] - pts[ids], axis=2), axis=1)) <= .04*size:
                return d
        # In heavy blur, fall back to symmetric matching of two components.
        # This lower-quality label is for display only (below motion threshold).
        area = stats[ids, 4]
        shapes = np.sort(stats[ids, 2:4], axis=1)
        if (np.linalg.norm(midpoint - center) <= .068 * size
                and .18 * size <= radius <= .29 * size
                and .007 * size**2 <= area.min() and area.max() <= .043 * size**2
                and area.min() >= .56 * area.max()
                and (shapes.min(axis=0) >= .57 * shapes.max(axis=0)).all()):
            return Detection('activated', midpoint, _ordered(pair, midpoint), .70)
    return None
