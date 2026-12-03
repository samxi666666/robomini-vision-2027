"""Geometry of robomini_sim commit 7cb65610682e4e8ed74bf958864138d2b225c704.

No ROS dependency and no target ground-truth subscription. Target locations must
come from image features; the static field plane and calibrated launcher geometry
are allowed model parameters. All angles are radians; lengths are meters.

SDF joint poses default to CHILD-link coordinates. Thus the pitch joint is at
model z=.185+.145=.330, world z=.640. The .185 link pose is not the joint pivot.
See SDFormat model-kinematics docs and assets/models/launcher/model.sdf:117,224.
The source-derived muzzle kinematics were checked against native Gazebo on this
commit: yaw=.171114, pitch=.314253 gave feedback muzzle
(-.023016, -1.936806, .531466) m. Prediction differed by 4.43e-7m, within the
six-decimal feedback rounding. This checks kinematics, not visual centroids,
ballistic model accuracy, or a scored hit.
"""
import math
import numpy as np

SIM_COMMIT = "7cb65610682e4e8ed74bf958864138d2b225c704"
# world.sdf omits gravity; SDFormat 1.10 world default is -9.8 m/s².
# Vendor ros geometry.py uses 9.81 instead. Allow measured runtime override.
GRAVITY = 9.8
TARGET_RADIUS_M = .350
AXIS_HEIGHT_M = .928
LIGHT_CENTER_RADIUS_M = .0475
PLATE_DIAMETER_M = .195
BALL_RADIUS_M = .020
HIT_RADIUS_M = PLATE_DIAMETER_M / 2 + BALL_RADIUS_M
HIT_SLAB_HALF_M = .022 / 2 + BALL_RADIUS_M + .010
PITCH_MIN = math.radians(-10)
PITCH_MAX = math.radians(45)
YAW_LIMIT = math.pi / 2
CAMERA_SENSOR_YAW = 1.570796
# Gazebo sensor axes: +X optical forward, +Y left, +Z up.
R_SENSOR_OPENCV = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])


def _team(team):
    if team not in ("blue", "red"):
        raise ValueError("team must be blue or red")
    return -1. if team == "blue" else 1.


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1., 0, 0], [0, c, -s], [0, s, c]])


def quaternion_rotation(q_wxyz):
    q = np.asarray(q_wxyz, float).reshape(-1)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-9:
        raise ValueError("q must be a finite nonzero quaternion [w,x,y,z]")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def camera_pose(team, yaw, pitch, q_wxyz=None):
    """Camera/muzzle world poses from joint feedback, optionally IMU rotation.

    q_wxyz, if supplied, must be the WORLD orientation of pitch_link. Launcher
    IMU fallback in the vendor node omits red base pi: prefer valid IMU data or
    joint feedback for red. Translation uses the source-derived fixed pivot.
    """
    side = _team(team)
    yaw, pitch = float(yaw), float(pitch)
    if not np.isfinite([yaw, pitch]).all():
        raise ValueError("joint feedback must be finite")
    base_yaw = 0. if team == "blue" else math.pi
    Q = _rz(base_yaw+yaw) @ _rx(pitch) if q_wxyz is None else quaternion_rotation(q_wxyz)
    pivot = np.array([0., side*2.07, .31+.185+.145])
    camera = pivot + Q @ np.array([0., .036, -.070])
    muzzle = pivot + Q @ np.array([0., .095, -.145])
    direction = Q @ np.array([0., 1., 0.])
    return dict(camera_world_m=camera,
                R_world_camera=Q @ _rz(CAMERA_SENSOR_YAW) @ R_SENSOR_OPENCV,
                muzzle_world_m=muzzle, spawn_world_m=muzzle+.025*direction,
                barrel_direction=direction, pitch_pivot_world_m=pivot,
                R_world_pitch=Q)


def nominal_camera_matrix(width=1280, height=720):
    """HFOV-derived fallback; use the simulator's CameraInfo K when available."""
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    f = width/(2*math.tan(1.047198/2))
    return np.array([[f, 0., width/2], [0., f, height/2], [0., 0., 1.]])


def image_points_to_target(light_centers, K, team, yaw, pitch, q_wxyz=None):
    """Back-project detected light centers, returning the observed target center.

    Each ray intersects the visible front of the light boxes: y=±.128, from
    centers ±.123 and half-depth .005. Averaging in this physical plane avoids
    perspective bias from averaging image pixels first. The resulting x,z are
    retained; y is moved to the hit-plane center ±.116. Input pixels must be
    undistorted (the unmodified simulator camera has no distortion configured).
    Accept 2 or 4 symmetric bars; the caller must require pending before aiming.
    """
    side = _team(team)
    points = np.asarray(light_centers, float)
    K = np.asarray(K, float)
    if (points.ndim != 2 or points.shape[1] != 2 or points.shape[0] not in (2, 4)
            or not np.isfinite(points).all()):
        raise ValueError("expected two or four finite detected light centers")
    if (K.shape != (3, 3) or not np.isfinite(K).all()
            or K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(K[2], [0, 0, 1])):
        raise ValueError("invalid CameraInfo matrix")
    pose = camera_pose(team, yaw, pitch, q_wxyz)
    rays_camera = np.linalg.solve(K, np.c_[points, np.ones(len(points))].T).T
    rays_world = (pose["R_world_camera"] @ rays_camera.T).T
    denom = rays_world[:, 1]
    if np.any(np.abs(denom) < 1e-8):
        return None
    scales = (side*.128-pose["camera_world_m"][1])/denom
    if np.any(scales <= 0):
        return None
    intersect = pose["camera_world_m"] + scales[:, None]*rays_world
    center = intersect.mean(axis=0)
    center[1] = side*.116
    return center


def world_point_to_pixel(point, K, team, yaw, pitch, q_wxyz=None):
    """Forward projection for numerical tests and debug overlays only."""
    pose = camera_pose(team, yaw, pitch, q_wxyz)
    pc = pose["R_world_camera"].T @ (np.asarray(point, float)-pose["camera_world_m"])
    if pc[2] <= 0:
        return None
    uvw = np.asarray(K, float) @ pc
    return uvw[:2]/uvw[2]


def rotor_angle(observed_target):
    """World X-Z angle of an IMAGE-derived target; positive is toward +Z."""
    p = np.asarray(observed_target, float)
    return math.atan2(p[2]-AXIS_HEIGHT_M, p[0])


def rotate_observed_target(observed_target, delta_rad):
    """Rotate the measured target about the known rotor axis by a fitted delta.

    No target index, activation state, hub angle, or oracle target position is
    accepted. The caller must reset prediction when its visual target is stale.
    """
    p = np.asarray(observed_target, float)
    if p.shape != (3,) or not np.isfinite(p).all() or not np.isfinite(delta_rad):
        raise ValueError("target and angle increment must be finite")
    c, s = math.cos(delta_rad), math.sin(delta_rad)
    x, z = p[0], p[2]-AXIS_HEIGHT_M
    return np.array([c*x-s*z, p[1], AXIS_HEIGHT_M+s*x+c*z])


def impact_at_plane(team, yaw, pitch, speed=12., plane_y=None, gravity=GRAVITY):
    """Vacuum ballistic crossing of a static Y plane from the actual spawn point."""
    side = _team(team)
    speed = float(speed)
    if not np.isfinite(speed) or speed <= 0 or not np.isfinite(gravity) or gravity <= 0:
        raise ValueError("speed must be positive")
    pose = camera_pose(team, yaw, pitch)
    spawn, direction = pose["spawn_world_m"], pose["barrel_direction"]
    y = side*.116 if plane_y is None else float(plane_y)
    if abs(direction[1]) < 1e-9:
        return None
    flight = (y-spawn[1])/(speed*direction[1])
    if flight <= 0:
        return None
    impact = spawn + speed*flight*direction + np.array([0., 0., -.5*gravity*flight**2])
    return dict(impact_world_m=impact, flight_time_s=flight, spawn_world_m=spawn)


def solve_ballistic(team, target_world_m, speed=12., gravity=GRAVITY):
    """Solve a stationary image-derived target, including moving muzzle origin.

    The vendor helper holds its provided muzzle fixed. Here spawn is recomputed
    for the requested yaw and pitch, including the .025m spawn offset. Impossible
    or out-of-limit shots return None instead of quietly clamping and firing.
    The baseline models unmodified Gazebo gravity/no drag, not real ping-pong.
    """
    side = _team(team)
    target = np.asarray(target_world_m, float)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("target must be a finite 3-vector")
    if not np.isfinite(speed) or not .5 <= speed <= 100.:
        raise ValueError("speed outside plugin-supported [.5,100] m/s")
    dx, dy = target[0], target[1]-side*2.07
    yaw = math.atan2(-dx, dy) if team == "blue" else math.atan2(dx, -dy)
    if abs(yaw) > YAW_LIMIT:
        return None

    def error(pitch):
        result = impact_at_plane(team, yaw, pitch, speed, target[1], gravity)
        return None if result is None else result["impact_world_m"][2]-target[2]

    lo, hi = PITCH_MIN, PITCH_MAX
    flo, fhi = error(lo), error(hi)
    if flo is None or fhi is None or flo > 0 or fhi < 0:
        return None
    for _ in range(60):
        mid = (lo+hi)/2
        if error(mid) < 0:
            lo = mid
        else:
            hi = mid
    pitch = (lo+hi)/2
    result = impact_at_plane(team, yaw, pitch, speed, target[1], gravity)
    result.update(yaw_rad=yaw, pitch_rad=pitch, target_world_m=target.copy(),
                  residual_m=float(np.linalg.norm(result["impact_world_m"]-target)))
    return result


def solve_intercept(team, target_predictor, speed=12., delay_s=0., max_iterations=20,
                    gravity=GRAVITY):
    """Solve moving target at delay+flight, using an observation-only predictor.

    target_predictor(horizon_s) must return a visual/model-predicted world point
    or None when prediction is unavailable. delay_s is a measured total capture,
    processing and command/actuation delay. Vendor source adds no mechanical
    fire_delay; servo settling is NOT instant and must be gated by the caller.
    Returns None if the fixed-point flight-time solution fails to converge.
    """
    if not np.isfinite(delay_s) or delay_s < 0:
        raise ValueError("delay_s must be finite and nonnegative")
    flight = .17
    for _ in range(max_iterations):
        target = target_predictor(delay_s+flight)
        if target is None:
            return None
        solution = solve_ballistic(team, target, speed, gravity)
        if solution is None:
            return None
        next_flight = solution["flight_time_s"]
        if abs(next_flight-flight) < 1e-7:
            solution["prediction_horizon_s"] = delay_s+next_flight
            solution["delay_s"] = delay_s
            return solution
        flight = next_flight
    return None
