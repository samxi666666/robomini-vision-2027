"""Capture-pose pairing using allowed gimbal feedback only.

No ROS, simulator truth or production imports. Input stamps must share the image
clock. The current GimbalToVision interface has no header, so receipt-time stamps
cannot reveal actual sensor age or eliminate a fixed transport/sampling delay.
Only a bounded bracket is interpolated; select_capture_feedback exposes the
existing age-limited nearest fallback separately. No angular extrapolation occurs.
"""
from bisect import bisect_left
import copy
import math


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError('non-finite feedback value')
    return number


def _ordered(samples):
    unique, duplicates = [], 0
    try:
        for raw in samples:
            stamp = _finite(raw['stamp'])
            if unique and stamp < float(unique[-1]['stamp'])-1e-9:
                return None, 0  # Do not sort across a clock reset.
            if unique and abs(stamp-float(unique[-1]['stamp'])) <= 1e-9:
                unique[-1] = raw  # Last received observation wins a clock tie.
                duplicates += 1
            else:
                unique.append(raw)
    except (ValueError, TypeError, KeyError):
        return None, 0
    return unique, duplicates


def _quaternion(raw):
    if raw is None:
        return None
    if len(raw) != 4:
        raise ValueError('q must be w,x,y,z')
    q = [_finite(v) for v in raw]
    norm = math.sqrt(sum(v*v for v in q))
    if norm < 1e-9:
        raise ValueError('zero quaternion')
    return [v/norm for v in q]


def _pose(raw):
    yaw, pitch = _finite(raw['yaw']), _finite(raw['pitch'])
    q = _quaternion(raw.get('q'))
    return yaw, pitch, q


def _short_delta(first, second):
    return math.atan2(math.sin(second-first), math.cos(second-first))


def _slerp(first, second, amount):
    dot = sum(a*b for a, b in zip(first, second))
    if dot < 0:
        second = [-v for v in second]
        dot = -dot
    dot = min(1., max(-1., dot))
    angle = math.acos(dot)
    if dot > .9995:
        q = [a+amount*(b-a) for a, b in zip(first, second)]
    else:
        denom = math.sin(angle)
        left = math.sin((1.-amount)*angle)/denom
        right = math.sin(amount*angle)/denom
        q = [left*a+right*b for a, b in zip(first, second)]
    return _quaternion(q), 2*angle


def _context(ordered, stamp, duplicates, timestamp_basis):
    nearest = min(ordered, key=lambda f: abs(float(f['stamp'])-stamp))
    times = [float(f['stamp']) for f in ordered]
    index = bisect_left(times, stamp)
    exact = next((i for i in (index, index-1) if 0 <= i < len(times) and abs(times[i]-stamp) <= 1e-9), None)
    bracket = None if index == 0 or index == len(times) else (ordered[index-1], ordered[index])
    info = dict(timestamp_basis=timestamp_basis, source_sensor_age_known=False,
                image_stamp_s=stamp, nearest_stamp_s=float(nearest['stamp']),
                nearest_age_s=abs(float(nearest['stamp'])-stamp),
                bracket_stamps_s=None if bracket is None else [float(f['stamp']) for f in bracket],
                bracket_span_s=None if bracket is None else float(bracket[1]['stamp'])-float(bracket[0]['stamp']),
                interpolation_fraction=None, duplicates_collapsed=duplicates)
    return nearest, exact, bracket, info


def interpolate_capture_feedback(samples, image_stamp_s, *, max_bracket_gap_s=.06,
                                  max_orientation_delta_rad=.40,
                                  timestamp_basis='feedback_receipt_ros_clock'):
    """Return an exact/bounded-interpolated capture estimate, otherwise None.

    The returned ``stamp`` is the image time ONLY for an interpolated estimate;
    _sync retains actual bracket times, span and nearest age. Latest feedback for
    watchdog/settling remains a separate untouched raw observation in the caller.
    Angles use wrapped yaw + linear pitch. A supplied q is SLERPed independently;
    it is never synthesized from stale 20Hz joint angles over a fresh IMU q.
    max_orientation_delta_rad prevents interpolating an abrupt pose/frame jump.
    """
    stamp = _finite(image_stamp_s)
    if (not math.isfinite(max_bracket_gap_s) or max_bracket_gap_s <= 0
            or not math.isfinite(max_orientation_delta_rad) or max_orientation_delta_rad <= 0):
        raise ValueError('sync limits must be finite and positive')
    ordered, duplicates = _ordered(samples)
    if not ordered:
        return None
    nearest, exact, bracket, info = _context(ordered, stamp, duplicates, timestamp_basis)
    try:
        if exact is not None:
            raw = ordered[exact]
            yaw, pitch, q = _pose(raw)
            result = copy.deepcopy(raw)
            result.update(yaw=yaw, pitch=pitch)
            if q is not None:
                result['q'] = q
            info.update(method='exact', capture_stamp_s=float(raw['stamp']), quaternion_angle_rad=0.)
            result['_sync'] = info
            return result
        if bracket is None or info['bracket_span_s'] > max_bracket_gap_s+1e-9:
            return None
        left, right = bracket
        a = (stamp-float(left['stamp']))/info['bracket_span_s']
        if not 0 < a < 1:
            return None
        ly, lp, lq = _pose(left)
        ry, rp, rq = _pose(right)
        if (lq is None) != (rq is None):
            return None
        yaw_delta = _short_delta(ly, ry)
        if lq is not None:
            q, rotation = _slerp(lq, rq, a)
        else:
            q, rotation = None, math.hypot(yaw_delta, rp-lp)
        if rotation > max_orientation_delta_rad:
            return None
        result = copy.deepcopy(left)  # Discrete counters/speeds are not invented.
        yaw = ly+a*yaw_delta
        result.update(stamp=stamp, yaw=math.atan2(math.sin(yaw), math.cos(yaw)), pitch=lp+a*(rp-lp))
        if q is not None:
            result['q'] = q
        info.update(method='interpolated_slerp' if q is not None else 'interpolated_angles',
                    capture_stamp_s=stamp, interpolation_fraction=a, quaternion_angle_rad=rotation)
        result['_sync'] = info
        return result
    except (ValueError, TypeError, KeyError, ZeroDivisionError):
        return None


def select_capture_feedback(samples, image_stamp_s, *, max_bracket_gap_s=.06,
                             max_nearest_age_s=.15, max_orientation_delta_rad=.40,
                             timestamp_basis='feedback_receipt_ros_clock'):
    """Prefer bounded interpolation; retain explicit existing nearest fallback.

    A nearest result preserves its RAW stamp and is never called interpolated.
    This helper does not replace image-age/current-feedback-age/fire permission
    checks. It also cannot repair missing detections or bridge PhaseTracker gaps.
    """
    samples = list(samples)
    result = interpolate_capture_feedback(samples, image_stamp_s,
        max_bracket_gap_s=max_bracket_gap_s, max_orientation_delta_rad=max_orientation_delta_rad,
        timestamp_basis=timestamp_basis)
    if result is not None:
        return result
    if not math.isfinite(max_nearest_age_s) or max_nearest_age_s < 0:
        raise ValueError('nearest age limit must be finite and nonnegative')
    stamp = _finite(image_stamp_s)
    ordered, duplicates = _ordered(samples)
    if not ordered:
        return None
    nearest, _, _, info = _context(ordered, stamp, duplicates, timestamp_basis)
    if info['nearest_age_s'] > max_nearest_age_s+1e-9:
        return None
    try:
        yaw, pitch, q = _pose(nearest)
        result = copy.deepcopy(nearest)
        result.update(yaw=yaw, pitch=pitch)
        if q is not None:
            result['q'] = q
        info.update(method='nearest', capture_stamp_s=float(nearest['stamp']),
                    quaternion_angle_rad=None, fallback_reason='no_valid_bounded_interpolation')
        result['_sync'] = info
        return result
    except (ValueError, TypeError, KeyError):
        return None
