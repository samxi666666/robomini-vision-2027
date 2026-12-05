"""Pixel-driven controller for robomini_sim commit 7cb6561.

The only rune input used is its MODE. Target angles/states/speed ground truth
must not be supplied to this controller. Geometry is fixed scene calibration.
The pending-target orbit check is a prior from this simulator's source scene,
not a measured real-robot calibration or a read of target-position telemetry.
"""
from dataclasses import dataclass
import math
import cv2
import numpy as np
from .detector import Detector
from .geometry import estimate_pose
from .motion import PhaseTracker
from .partial_geometry import recover_partial_target, recover_active_motion_target
from . import simulation_geometry as sg


# Source-scene geometry, specific to the simulator commit named above. The
# 40 mm acceptance band is an engineering gate, not a validated real-world bound.
SOURCE_ORBIT_RADIUS_M = .350
SOURCE_ORBIT_TOLERANCE_M = .040
VISUAL_REJECTION_REASONS = frozenset({
    'no unique confident pending target', 'PnP rejected',
    'ray/plane reconstruction rejected', 'ray does not intersect visible target plane',
    'target outside source-scene orbit prior', 'partial source-plane geometry rejected',
})


def needs_visual_reacquisition(decision):
    """Distractors rejected by geometry must not prevent automatic visual search.

    Stale feedback/images, unknown mode and valid motion-history collection do
    not authorize a search movement. They retain the ordinary hold/watchdog.
    """
    return decision.target_world is None and decision.reason in VISUAL_REJECTION_REASONS


@dataclass
class Decision:
    yaw: float
    pitch: float
    fire: bool
    reason: str
    detections: list
    pose: object = None
    target_world: object = None
    flight_time: float = 0.
    yaw_vel: float = 0.
    pitch_vel: float = 0.
    geometry_method: str = 'none'
    observed_lamp_centers: object = None
    partial_residual_m: object = None


class SimController:
    def __init__(self,side='blue',fire_enabled=False,command_delay_s=.03,*,detector=None):
        if side not in ('blue','red'):raise ValueError('side must be blue or red')
        self.side=side;self.fire_enabled=fire_enabled;self.command_delay=command_delay_s
        self.detector=detector if detector is not None else Detector(side);self.tracker=PhaseTracker()
        self.mode=None;self.last_stamp=None;self.last_point=None
        self.stable=0;self.last_fire=-1e9
        self.partial_stable=0;self.partial_since=None;self.last_observation_kind=None

    def clear_observation(self):
        self.stable=0;self.last_point=None
        self.partial_stable=0;self.partial_since=None;self.last_observation_kind=None

    def observed_target(self,centers,K,dist,feedback):
        pixels=cv2.undistortPoints(centers.reshape(-1,1,2),K,dist,P=K).reshape(-1,2)
        return sg.image_points_to_target(pixels,K,self.side,feedback['yaw'],feedback['pitch'],
                                          q_wxyz=feedback.get('q'))

    def step(self,frame,stamp,now,K,dist,capture_feedback,current_feedback,mode):
        current=current_feedback
        hold=lambda reason,ds,pose=None:Decision(float(current['yaw']),float(current['pitch']),False,reason,ds,pose)
        if mode not in ('fixed','random_fixed','small','big'):
            return hold('unknown mode',[])
        previous_stamp=self.last_stamp
        if mode!=self.mode or (self.last_stamp is not None and stamp<=self.last_stamp):
            self.tracker.reset('mode or clock change');self.clear_observation()
            self.last_fire=-1e9
        self.mode=mode;self.last_stamp=stamp
        detections=self.detector.detect(frame)
        if now-stamp<-.05 or now-stamp>.25 or now-current['stamp']>.2:
            self.clear_observation()
            return hold('stale image or feedback',detections)
        pending=[d for d in detections if d.state in ('pending','partial_pending')]
        candidates=[];rejections=[]
        axis=np.array([0.,-.116 if self.side=='blue' else .116,.928])
        for d in pending:
            partial=d.state=='partial_pending'
            if d.confidence<(.86 if partial else .8):
                continue
            pose=None;recovery=None
            try:
                if partial:
                    recovery=recover_partial_target(d.light_centers,K,dist,self.side,capture_feedback)
                    if recovery is None:
                        rejections.append(('partial source-plane geometry rejected',None));continue
                    target=recovery['target_world_m']
                else:
                    pose=estimate_pose(d.light_centers,K,dist,.0475)
                    if pose is None:
                        rejections.append(('PnP rejected',None));continue
                    target=self.observed_target(d.light_centers,K,dist,capture_feedback)
                    if target is None:
                        rejections.append(('ray does not intersect visible target plane',pose));continue
            except (ValueError,cv2.error):
                rejections.append(('ray/plane reconstruction rejected',pose));continue
            target=np.asarray(target,float)
            radius=float(np.hypot(target[0],target[2]-.928))
            if not np.isfinite(radius) or abs(radius-SOURCE_ORBIT_RADIUS_M)>SOURCE_ORBIT_TOLERANCE_M:
                rejections.append(('target outside source-scene orbit prior',pose));continue
            candidates.append((d,pose,target,recovery))
        if len(candidates)!=1:
            self.clear_observation()
            # An activated plate can provide rotor motion while the next pending
            # plate is off-screen. It must never authorize aiming or firing.
            if mode in ('small','big'):
                for active in sorted((d for d in detections if d.state=='activated' and d.confidence>=.75),
                                     key=lambda d:d.confidence,reverse=True):
                    try:
                        motion=recover_active_motion_target(active.light_centers,K,dist,self.side,capture_feedback)
                    except (ValueError,cv2.error):continue
                    if motion is not None:
                        point=motion['target_world_m']
                        self.tracker.update(stamp,math.atan2(point[2]-.928,point[0]));break
            if len(pending)==1 and rejections:
                return hold(rejections[0][0],detections,rejections[0][1])
            return hold('no unique confident pending target',detections)
        d,pose,target,recovery=candidates[0]
        method='source_plane_three_lamp' if recovery is not None else 'pnp_four_lamp'
        dt=0. if previous_stamp is None else max(0.,stamp-previous_stamp)
        max_speed=0. if mode in ('fixed','random_fixed') else .35*(math.pi/3 if mode=='small' else 2.09)
        nearby=(self.last_point is not None
                and np.linalg.norm(target-self.last_point)<=.010+max_speed*dt)
        self.stable=self.stable+1 if self.last_point is not None and np.linalg.norm(target-self.last_point)<.12 else 1
        if recovery is not None:
            consecutive=(nearby and self.last_observation_kind==method and previous_stamp is not None
                         and 0<stamp-previous_stamp<=.10 and self.partial_since is not None)
            self.partial_stable=self.partial_stable+1 if consecutive else 1
            if not consecutive:self.partial_since=stamp
        else:
            self.partial_stable=0;self.partial_since=None
        self.last_observation_kind=method
        self.last_point=target.copy()
        angle=math.atan2(target[2]-axis[2],target[0]-axis[0])
        self.tracker.update(stamp,angle)
        if mode in ('small','big') and not self.tracker.last_update_accepted:
            self.clear_observation()
            return hold('motion observation rejected',detections,pose)
        motion_ready=True;model=None
        if mode in ('small','big'):
            # Fit once per frame; intercept iteration reuses that model.
            model=self.tracker.predict(0.,mode=mode)
            motion_ready=model is not None

        def predict(horizon):
            if mode in ('fixed','random_fixed') or not motion_ready:return target
            if not 0<=horizon<=model.get('validated_horizon_s',1.):
                raise ValueError('prediction horizon exceeds validated model range')
            if mode=='small':
                delta=model['speed_rad_s']*horizon
            else:
                a,w,phi=model['a'],model['omega'],model['phase']
                t=self.tracker.samples[-1][0]-self.tracker.samples[0][0]
                delta=model['direction']*((2.090-a)*horizon+a/w*(math.cos(w*t+phi)-math.cos(w*(t+horizon)+phi)))
            theta=model['angle_rad']+delta
            return axis+np.array([.35*math.cos(theta),0,.35*math.sin(theta)])

        try:
            shot=sg.solve_intercept(self.side,predict,speed=current.get('bullet_speed',12.),
                                    delay_s=max(0.,now-stamp)+self.command_delay)
        except ValueError:
            return hold('ballistic solution unavailable',detections,pose)
        if shot is None:return hold('no feasible intercept',detections,pose)
        yaw,pitch=shot['yaw_rad'],shot['pitch_rad']
        yaw_vel=pitch_vel=0.
        if motion_ready and mode in ('small','big'):
            later=sg.solve_intercept(self.side,predict,speed=current.get('bullet_speed',12.),
                    delay_s=max(0.,now-stamp)+self.command_delay+1/60)
            if later is not None:
                yaw_vel=(later['yaw_rad']-yaw)*60
                pitch_vel=(later['pitch_rad']-pitch)*60
        settled=max(abs(yaw-current['yaw']),abs(pitch-current['pitch']))<math.radians(.8)
        confirmed=(self.stable>=3 if recovery is None else
                   self.partial_stable>=6 and stamp-self.partial_since>=.15)
        fire=self.fire_enabled and confirmed and motion_ready and settled and now-self.last_fire>=.4
        if fire:
            self.last_fire=now
            if recovery is not None:self.partial_stable=0;self.partial_since=None
        reason='fire request' if fire else ('collecting motion history' if not motion_ready else
                                          'confirming three-lamp geometry' if recovery is not None and not confirmed else
                                          'tracking' if not settled else 'aligned; fire disabled or gated')
        return Decision(yaw,pitch,fire,reason,detections,pose,target,shot['flight_time_s'],yaw_vel,pitch_vel,
                        method,d.light_centers,None if recovery is None else recovery['max_slot_residual_m'])
