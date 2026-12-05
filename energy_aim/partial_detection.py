"""Conservative three-lamp hypotheses inside YOLO ROIs, using real pixels only."""
import math
import cv2
import numpy as np
from .detector import Detection, _ordered


def detect_partial_pending(frame, detector, existing_detections=()):
    bars = detector._bars(frame)[:24]
    h, w = frame.shape[:2]
    results = []
    for pair in detector._pairs(bars):
        first, second = (bars[i] for i in pair.ids)
        avg_length = (first.length+second.length)/2
        if not 2.0 <= 2*pair.radius/avg_length <= 4.4:
            continue
        for third_id, third in enumerate(bars):
            if third_id in pair.ids or abs(float(pair.axis@third.axis)) > .35:
                continue
            selected = [first, second, third]
            if min(b.length for b in selected)/max(b.length for b in selected) < .65:
                continue
            if min(b.width for b in selected)/max(b.width for b in selected) < .50:
                continue
            lines = np.column_stack([pair.axis, -third.axis])
            if abs(float(np.linalg.det(lines))) < .65:
                continue
            along = np.linalg.solve(lines, third.center-pair.center)
            center = pair.center+along[0]*pair.axis
            points = np.array([b.center for b in selected])
            radii = np.linalg.norm(points-center, axis=1)
            radius = float(radii.mean())
            if radius <= 3 or radii.min()/radii.max() < .80:
                continue
            offset = float(np.linalg.norm(center-pair.center))/radius
            if offset > .14:
                continue
            third_direction = (third.center-center)/radii[2]
            orthogonal = abs(float(third_direction@pair.axis))
            if orthogonal > .30 or abs(float(third.axis@third_direction)) < .94:
                continue
            # Only complete observed bars. A crop boundary is not an occlusion witness.
            complete = True
            for b in selected:
                normal = np.array([-b.axis[1], b.axis[0]])
                corners = np.array([b.center+s*b.length/2*b.axis+t*b.width/2*normal
                                    for s, t in [(-1,-1),(-1,1),(1,-1),(1,1)]])
                if corners[:, 0].min() <= 1 or corners[:, 0].max() >= w-2 or corners[:, 1].min() <= 1 or corners[:, 1].max() >= h-2:
                    complete = False;break
            if not complete:
                continue
            # Never override an already coherent full/activated plate at this center.
            if any(np.linalg.norm(d.center-center) < max(3., .22*radius) for d in existing_detections):
                continue
            ids = set(pair.ids+(third_id,))
            # Do not select an arbitrary three of four visible radial arms.
            extra = False
            for bar_id, b in enumerate(bars):
                if bar_id in ids:
                    continue
                delta = b.center-center;r = np.linalg.norm(delta)
                if .72*radius < r < 1.28*radius and abs(float(b.axis@(delta/r))) > .90:
                    extra = True;break
            if extra:
                continue
            quality = min(.95, float(1-.5*offset-.4*orthogonal-.5*(1-radii.min()/radii.max())))
            if quality < .86:
                continue
            candidate = Detection('partial_pending', center, _ordered(points, center), quality)
            if not any(np.linalg.norm(d.center-center) < .2*radius for d in results):
                results.append(candidate)
    return sorted(results, key=lambda d:d.confidence, reverse=True)
