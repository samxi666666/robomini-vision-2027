"""Pixel-driven controller for robomini_sim commit 7cb6561.

The only rune input used is its MODE. Target angles/states/speed ground truth
must not be supplied to this controller. Geometry is fixed scene calibration.
"""
from dataclasses import dataclass
import math
import cv2
import numpy as np
from .detector import Detector
from .geometry import estimate_pose
from .motion import PhaseTracker
from . import simulation_geometry as sg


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


class SimController:
    def __init__(self,side='blue',fire_enabled=False,command_delay_s=.03):
        if side not in ('blue','red'):raise ValueError('side must be blue or red')
        self.side=side;self.fire_enabled=fire_enabled;self.command_delay=command_delay_s
        self.detector=Detector(side);self.tracker=PhaseTracker()
        self.mode=None;self.last_stamp=None;self.last_point=None
        self.stable=0;self.last_fire=-1e9

    def observed_target(self,centers,K,dist,feedback):
        pixels=cv2.undistortPoints(centers.reshape(-1,1,2),K,dist,P=K).reshape(-1,2)
        return sg.image_points_to_target(pixels,K,self.side,feedback['yaw'],feedback['pitch'],
                                          q_wxyz=feedback.get('q'))

    def step(self,frame,stamp,now,K,dist,capture_feedback,current_feedback,mode):
        current=current_feedback
        hold=lambda reason,ds,pose=None:Decision(float(current['yaw']),float(current['pitch']),False,reason,ds,pose)
        if mode not in ('fixed','random_fixed','small','big'):
            return hold('unknown mode',[])
        if mode!=self.mode or (self.last_stamp is not None and stamp<=self.last_stamp):
            self.tracker.reset('mode or clock change');self.stable=0;self.last_point=None
            self.last_fire=-1e9
        self.mode=mode;self.last_stamp=stamp
        detections=self.detector.detect(frame)
        if now-stamp<-.05 or now-stamp>.25 or now-current['stamp']>.2:
            self.stable=0
            return hold('stale image or feedback',detections)
        pending=[d for d in detections if d.state=='pending']
        if len(pending)!=1 or pending[0].confidence<.8:
            self.stable=0;self.last_point=None
            # An activated plate can provide rotor motion while the next pending
            # plate is off-screen. It must never authorize aiming or firing.
            if mode in ('small','big'):
                for active in sorted((d for d in detections if d.state=='activated' and d.confidence>=.75),
                                     key=lambda d:d.confidence,reverse=True):
                    try:point=self.observed_target(active.light_centers,K,dist,capture_feedback)
                    except (ValueError,cv2.error):continue
                    if point is not None and .25<np.hypot(point[0],point[2]-.928)<.45:
                        self.tracker.update(stamp,math.atan2(point[2]-.928,point[0]));break
            return hold('no unique confident pending target',detections)
        d=pending[0]
        pose=estimate_pose(d.light_centers,K,dist,.0475)
        if pose is None:
            self.stable=0
            return hold('PnP rejected',detections)
        try:
            target=self.observed_target(d.light_centers,K,dist,capture_feedback)
        except ValueError:
            self.stable=0
            return hold('ray/plane reconstruction rejected',detections,pose)
        if target is None:
            return hold('ray does not intersect visible target plane',detections,pose)
        target=np.asarray(target,float)
        self.stable=self.stable+1 if self.last_point is not None and np.linalg.norm(target-self.last_point)<.12 else 1
        self.last_point=target.copy()
        # Static scene calibration, not target position read from RuneState.
        axis=np.array([0.,-.116 if self.side=='blue' else .116,.928])
        angle=math.atan2(target[2]-axis[2],target[0]-axis[0])
        self.tracker.update(stamp,angle)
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
        fire=self.fire_enabled and self.stable>=3 and motion_ready and settled and now-self.last_fire>=.4
        if fire:self.last_fire=now
        reason='fire request' if fire else ('collecting motion history' if not motion_ready else
                                          'tracking' if not settled else 'aligned; fire disabled or gated')
        return Decision(yaw,pitch,fire,reason,detections,pose,target,shot['flight_time_s'],yaw_vel,pitch_vel)
