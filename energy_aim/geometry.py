"""Planar light-center PnP and explicit camera-to-gimbal aiming geometry.

The default marker model is a DEMONSTRATION assumption: four perpendicular,
equally spaced light-bar centers. Measure these centers on the actual target.
A symmetric cross has an unavoidable 90-degree in-plane orientation ambiguity.
"""
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


R_BASE_CAMERA = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])


@dataclass
class Pose:
    rvec: np.ndarray
    tvec: np.ndarray
    reprojection_error: float


def _camera_matrix(K):
    K = np.asarray(K, dtype=np.float64)
    if (K.shape != (3, 3) or not np.isfinite(K).all()
            or K[0, 0] <= 0 or K[1, 1] <= 0
            or not np.allclose(K[2], [0, 0, 1])
            or abs(K[0, 1]) > 1e-8 or abs(K[1, 0]) > 1e-8):
        raise ValueError("K must be a finite calibrated 3x3 pinhole matrix")
    return K


def estimate_pose(light_centers, K, dist=None, arm_radius_m=None,
                  max_reproj_px=3.0, object_points_m=None) -> Optional[Pose]:
    """Return the best positive-depth IPPE pose, or None for a bad observation.

    Image points must correspond, in order, to object points. For the default
    diamond the order is top, right, bottom, left around the detected center.
    ``arm_radius_m`` is target center to LIGHT-BAR CENTER, not disk radius.
    For measured non-ideal geometry pass exactly four coplanar object points in
    meters. Their origin must be the intended aim point. Distortion coefficients
    and K must correspond to the input image resolution. No fake calibration is
    supplied by this module.
    """
    K = _camera_matrix(K)
    pts = np.asarray(light_centers, dtype=np.float64)
    if pts.shape != (4, 2) or not np.isfinite(pts).all():
        return None
    if not np.isfinite(max_reproj_px) or max_reproj_px <= 0:
        raise ValueError("max_reproj_px must be positive")
    if object_points_m is None:
        if arm_radius_m is None or not np.isfinite(arm_radius_m) or arm_radius_m <= 0:
            raise ValueError("measure arm_radius_m before metric pose estimation")
        r = float(arm_radius_m)
        obj = np.array([[0, -r, 0], [r, 0, 0], [0, r, 0], [-r, 0, 0]], np.float64)
    else:
        obj = np.asarray(object_points_m, dtype=np.float64)
        if obj.shape != (4, 3) or not np.isfinite(obj).all():
            raise ValueError("object_points_m must be four finite 3D points")
        if np.linalg.matrix_rank(obj - obj.mean(axis=0), tol=1e-9) != 2:
            raise ValueError("IPPE requires non-collinear coplanar object points")
    D = np.zeros(5, np.float64) if dist is None else np.asarray(dist, dtype=np.float64).reshape(-1)
    if D.size not in (4, 5, 8, 12, 14) or not np.isfinite(D).all():
        raise ValueError("invalid OpenCV distortion coefficients")
    if abs(cv2.contourArea(pts.astype(np.float32))) < 1.0:
        return None
    try:
        result = cv2.solvePnPGeneric(obj, pts, K, D, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return None
    if not result[0]:
        return None
    candidates = []
    for rvec, tvec in zip(result[1], result[2]):
        if not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
            continue
        R, _ = cv2.Rodrigues(rvec)
        camera_points = (R @ obj.T).T + tvec.reshape(1, 3)
        if np.any(camera_points[:, 2] <= 0):
            continue
        projected, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
        err = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - pts) ** 2, axis=1))))
        if err <= max_reproj_px:
            candidates.append(Pose(rvec.reshape(3), tvec.reshape(3), err))
    return min(candidates, key=lambda p: p.reprojection_error) if candidates else None


def aim_angles(point_camera, R_base_camera=None, t_base_camera=None,
               current_yaw_deg=0.0, current_pitch_deg=0.0):
    """LOS angles and required joint increments, all returned angles in degrees.

    Base axes: x forward, y left, z up. Camera axes: x right, y down, z forward.
    p_base = R_base_camera @ p_camera + t_base_camera, where t is the camera
    origin relative to the chosen base/gimbal origin, in meters. If the camera
    moves with the gimbal, R and t must include the measured current joint pose.
    Yaw is positive left; pitch is positive up. This is line-of-sight geometry:
    muzzle offset, drag, gravity, servo zero offset, and joint limits require
    separate calibration/control. The result never authorizes firing.
    """
    p = np.asarray(point_camera, np.float64).reshape(-1)
    R = R_BASE_CAMERA.copy() if R_base_camera is None else np.asarray(R_base_camera, np.float64)
    t = np.zeros(3) if t_base_camera is None else np.asarray(t_base_camera, np.float64).reshape(-1)
    if p.shape != (3,) or t.shape != (3,) or not np.isfinite(p).all() or not np.isfinite(t).all():
        raise ValueError("point and translation must be finite 3-vectors")
    if (R.shape != (3, 3) or not np.isfinite(R).all()
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(R), 1.0, atol=1e-6)):
        raise ValueError("R_base_camera must be a proper rotation matrix")
    if not np.isfinite([current_yaw_deg, current_pitch_deg]).all():
        raise ValueError("current angles must be finite")
    q = R @ p + t
    distance = float(np.linalg.norm(q))
    if distance <= 1e-9:
        raise ValueError("target coincides with aim origin")
    yaw = float(np.degrees(np.arctan2(q[1], q[0])))
    pitch = float(np.degrees(np.arctan2(q[2], np.hypot(q[0], q[1]))))
    return dict(target_base_m=q.tolist(), distance_m=distance, yaw_deg=yaw,
                pitch_deg=pitch, delta_yaw_deg=(yaw-float(current_yaw_deg)+180.) % 360.-180.,
                delta_pitch_deg=pitch-float(current_pitch_deg))
