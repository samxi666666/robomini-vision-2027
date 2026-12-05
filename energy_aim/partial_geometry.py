"""Observed-lamp constraints on the calibrated simulator plane; not full PnP.

No missing image point or target state is manufactured. The plane, lamp spacing,
rotor center and radial lamp directions are priors of the pinned source scene.
They must not be applied to an uncalibrated physical camera/launcher.
"""
from itertools import combinations, permutations
import math
import cv2
import numpy as np
from . import simulation_geometry as sg
from .geometry import _camera_matrix


def recover_partial_target(light_centers, K, dist, side, feedback):
    pixels = np.asarray(light_centers, dtype=float)
    if pixels.shape != (3, 2) or not np.isfinite(pixels).all():
        return None
    K = _camera_matrix(K)
    D = np.zeros(5) if dist is None else np.asarray(dist, float).reshape(-1)
    if D.size not in (4, 5, 8, 12, 14) or not np.isfinite(D).all():
        return None
    uv = cv2.undistortPoints(pixels.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
    pose = sg.camera_pose(side, feedback['yaw'], feedback['pitch'], q_wxyz=feedback.get('q'))
    sign = -1. if side == 'blue' else 1.
    rays = (pose['R_world_camera'] @ np.linalg.solve(K, np.c_[uv, np.ones(3)].T)).T
    if np.any(np.abs(rays[:, 1]) < 1e-9):
        return None
    scales = (sign*.128-pose['camera_world_m'][1])/rays[:, 1]
    if np.any(scales <= 0):
        return None
    observed = pose['camera_world_m'] + scales[:, None]*rays
    pairs = sorted(((float(np.linalg.norm(observed[i]-observed[j])), i, j)
                    for i, j in combinations(range(3), 2)), reverse=True)
    distance, i, j = pairs[0]
    if abs(distance-.095) > .010 or distance-pairs[1][0] < .012:
        return None
    k = next(k for k in range(3) if k not in (i, j))
    center = (observed[i]+observed[j])/2
    a, b = observed[j]-observed[i], observed[k]-center
    if abs(float(np.linalg.norm(b))-.0475) > .006:
        return None
    if abs(float(a@b))/(np.linalg.norm(a)*np.linalg.norm(b)) > .16:
        return None
    radius = math.hypot(center[0], center[2]-.928)
    if abs(radius-.350) > .040:
        return None
    radial = np.array([center[0], 0., center[2]-.928])/radius
    tangent = np.array([-radial[2], 0., radial[0]])
    slots = .0475*np.array([radial, tangent, -radial, -tangent])
    offsets = observed-center
    best = min((float(np.max(np.linalg.norm(offsets-slots[list(ids)], axis=1))), ids)
               for ids in permutations(range(4), 3))
    if best[0] > .008:
        return None
    target = center.copy();target[1] = sign*.116
    return dict(target_world_m=target, observed_world_m=observed,
                observed_slot_ids=best[1], max_slot_residual_m=best[0],
                opposite_distance_m=distance, geometry_method='source_plane_three_lamp',
                full_pnp_pose=False)


def recover_active_motion_target(light_centers, K, dist, side, feedback):
    """Constrain two observed active-lamp candidates for MOTION SAMPLING ONLY.

    In the pinned source ApplyLights, active switches on only bar_tangential_1
    and bar_tangential_2 (C++ bar indices2/3). Their centers must therefore lie
    at +/- .0475m along the tangent to the recovered center's rotor radius.
    The recovered geometry does not identify a physical plate or prove a lamp
    state. A caller may use a previously classified active detection to maintain
    rotor phase, but must never use this result to aim or fire at that plate.

    Only two actual rays are used. No missing pixels, RuneState, target identity
    or hidden hub angle is supplied. Plane/size/alignment priors are simulator-
    specific; pose/time errors and matching same-color background pairs remain
    possible. Invalid calibration/feedback follows the existing ValueError
    rejection contract; invalid measurements return None.
    """
    pixels = np.asarray(light_centers, dtype=float)
    if pixels.shape != (2, 2) or not np.isfinite(pixels).all():
        return None
    K = _camera_matrix(K)
    D = np.zeros(5) if dist is None else np.asarray(dist, float).reshape(-1)
    if D.size not in (4, 5, 8, 12, 14) or not np.isfinite(D).all():
        return None
    uv = cv2.undistortPoints(pixels.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
    pose = sg.camera_pose(side, feedback['yaw'], feedback['pitch'], q_wxyz=feedback.get('q'))
    sign = -1. if side == 'blue' else 1.
    rays = (pose['R_world_camera'] @ np.linalg.solve(K, np.c_[uv, np.ones(2)].T)).T
    if np.any(np.abs(rays[:, 1]) < 1e-9):
        return None
    scales = (sign*.128-pose['camera_world_m'][1])/rays[:, 1]
    if np.any(scales <= 0) or not np.isfinite(scales).all():
        return None
    observed = pose['camera_world_m'] + scales[:, None]*rays
    if not np.isfinite(observed).all():
        return None
    pair = observed[1]-observed[0]
    distance = float(np.linalg.norm(pair))
    if abs(distance-.095) > .010:
        return None
    center = observed.mean(axis=0)
    radius = math.hypot(center[0], center[2]-.928)
    if abs(radius-.350) > .040:
        return None
    radial = np.array([center[0], 0., center[2]-.928])/radius
    tangent = np.array([-radial[2], 0., radial[0]])
    alignment = abs(float((pair/distance)@radial))
    if alignment > .16:
        return None
    offsets = observed-center
    # Same canonical IDs as recover_partial_target: 1=+tangent,3=-tangent.
    slots = {1: .0475*tangent, 3: -.0475*tangent}
    best = min((float(np.max(np.linalg.norm(offsets-np.array([slots[k] for k in ids]), axis=1))), ids)
               for ids in permutations((1, 3)))
    if best[0] > .008:
        return None
    target = center.copy();target[1] = sign*.116
    return dict(target_world_m=target, observed_world_m=observed,
                observed_slot_ids=best[1], max_slot_residual_m=best[0],
                opposite_distance_m=distance, radial_alignment_abs_dot=alignment,
                orbit_radius_error_m=abs(radius-.350),
                geometry_method='source_plane_active_two_lamp', full_pnp_pose=False,
                motion_only=True, aim_allowed=False, fire_allowed=False)
