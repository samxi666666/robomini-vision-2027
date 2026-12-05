"""Controller integration on projected source geometry, NOT native Gazebo."""
import math
import unittest
import cv2
import numpy as np
from energy_aim.sim_controller import SimController
from energy_aim import simulation_geometry as sg
from energy_aim.geometry import estimate_pose


def render(team,target,yaw,pitch,state='pending'):
    frame=np.zeros((720,1280,3),np.uint8)
    K=sg.nominal_camera_matrix();pose=sg.camera_pose(team,yaw,pitch)
    side=-1 if team=='blue' else 1
    for j in range(4) if state=='pending' else [1,3]:
        # Source lamps follow the rotor's radial/tangential directions.
        a=math.atan2(target[2]-.928,target[0])+j*math.pi/2
        radial=np.array([math.cos(a),0,math.sin(a)])
        tangent=np.array([-math.sin(a),0,math.cos(a)])
        center=target+.0475*radial;center[1]=side*.128
        points=np.array([center+s*.041/2*radial+t*.020/2*tangent for s,t in [(-1,-1),(1,-1),(1,1),(-1,1)]])
        pc=(pose['R_world_camera'].T@(points-pose['camera_world_m']).T).T
        uvw=(K@pc.T).T;uv=uvw[:,:2]/uvw[:,2:]
        cv2.fillConvexPoly(frame,np.rint(uv).astype(np.int32),(255,64,0) if team=='blue' else (13,20,255))
    return frame,K


class SimControllerTests(unittest.TestCase):
    def setup_target(self,team):
        target=np.array([.35*math.cos(.4),-.116 if team=='blue' else .116,.928+.35*math.sin(.4)])
        shot=sg.solve_ballistic(team,target)
        frame,K=render(team,target,shot['yaw_rad'],shot['pitch_rad'])
        fb=dict(yaw=shot['yaw_rad'],pitch=shot['pitch_rad'],bullet_speed=12.,stamp=0.)
        return target,frame,K,fb

    def test_both_sides_align_and_request_only_after_stability(self):
        for side in ['blue','red']:
            target,frame,K,fb=self.setup_target(side)
            c=SimController(side,fire_enabled=True)
            for i in range(3):
                t=i/60;fb['stamp']=t
                result=c.step(frame,t,t,K,np.zeros(5),fb,fb,'fixed')
                self.assertEqual(result.fire,i==2)
                self.assertLess(float(np.linalg.norm(result.target_world-target)),.003)
                self.assertLess(abs(result.yaw-fb['yaw']),.003)
                self.assertLess(abs(result.pitch-fb['pitch']),.003)

    def test_disabled_fire_stale_and_lost_target_hold(self):
        _,frame,K,fb=self.setup_target('blue');c=SimController('blue')
        for i in range(5):
            fb['stamp']=i/60
            r=c.step(frame,i/60,i/60,K,np.zeros(5),fb,fb,'fixed')
            self.assertFalse(r.fire)
        r=c.step(frame,.1,1.,K,np.zeros(5),fb,fb,'fixed')
        self.assertFalse(r.fire);self.assertIn('stale',r.reason)
        fb['stamp']=1.
        r=c.step(np.zeros_like(frame),1.,1.,K,np.zeros(5),fb,fb,'fixed')
        self.assertFalse(r.fire);self.assertEqual(r.yaw_vel,0.);self.assertEqual(r.pitch_vel,0.)
        self.assertEqual(r.yaw,fb['yaw']);self.assertEqual(r.pitch,fb['pitch'])

    def test_new_big_mode_collects_history_instead_of_firing(self):
        _,frame,K,fb=self.setup_target('blue');c=SimController('blue',True)
        for i in range(6):
            t=i/60;fb['stamp']=t
            r=c.step(frame,t,t,K,np.zeros(5),fb,fb,'big')
            self.assertFalse(r.fire);self.assertEqual(r.reason,'collecting motion history')

    def test_active_lights_preserve_motion_but_never_authorize_fire(self):
        c=SimController('blue',True)
        for i in range(25):
            t=i/60;a=.4+t*math.pi/3
            target=np.array([.35*math.cos(a),-.116,.928+.35*math.sin(a)])
            shot=sg.solve_ballistic('blue',target)
            frame,K=render('blue',target,shot['yaw_rad'],shot['pitch_rad'],state='activated')
            fb=dict(yaw=shot['yaw_rad'],pitch=shot['pitch_rad'],bullet_speed=12.,stamp=t)
            result=c.step(frame,t,t,K,np.zeros(5),fb,fb,'small')
            self.assertFalse(result.fire)
            self.assertIsNone(result.target_world)
        self.assertGreater(len(c.tracker.samples),20)
        self.assertIsNotNone(c.tracker.predict(.2,'small'))

    def test_off_orbit_cross_does_not_block_unique_source_plate(self):
        for side in ['blue','red']:
            with self.subTest(side=side):
                target,frame,K,fb=self.setup_target(side)
                fake=np.array([.12*math.cos(2.),-.116 if side=='blue' else .116,
                               .928+.12*math.sin(2.)])
                fake_frame,_=render(side,fake,fb['yaw'],fb['pitch'])
                combined=np.maximum(frame,fake_frame)
                controller=SimController(side,True)
                detected=controller.detector.detect(combined)
                pending=[d for d in detected if d.state=='pending']
                # Both crosses are strong visual matches; geometry, rather
                # than confidence ranking or hidden target truth, separates.
                self.assertEqual(len(pending),2)
                self.assertTrue(all(d.confidence>=.8 for d in pending))
                radii=[]
                for detection in pending:
                    self.assertIsNotNone(estimate_pose(detection.light_centers,K,np.zeros(5),.0475))
                    point=controller.observed_target(detection.light_centers,K,np.zeros(5),fb)
                    self.assertIsNotNone(point)
                    radii.append(float(np.hypot(point[0],point[2]-.928)))
                np.testing.assert_allclose(sorted(radii),[.12,.35],atol=.003)
                for i in range(3):
                    stamp=i/60;fb['stamp']=stamp
                    result=controller.step(combined,stamp,stamp,K,np.zeros(5),fb,fb,'fixed')
                    self.assertEqual(result.fire,i==2)
                    self.assertLess(float(np.linalg.norm(result.target_world-target)),.003)

    def test_multiple_on_orbit_pending_plates_still_never_authorize_fire(self):
        for side in ['blue','red']:
            with self.subTest(side=side):
                _,frame,K,fb=self.setup_target(side)
                other=np.array([.35*math.cos(2.),-.116 if side=='blue' else .116,
                                .928+.35*math.sin(2.)])
                other_frame,_=render(side,other,fb['yaw'],fb['pitch'])
                combined=np.maximum(frame,other_frame)
                controller=SimController(side,True)
                pending=[d for d in controller.detector.detect(combined) if d.state=='pending']
                self.assertEqual(len(pending),2)
                self.assertTrue(all(d.confidence>=.8 for d in pending))
                for detection in pending:
                    self.assertIsNotNone(estimate_pose(detection.light_centers,K,np.zeros(5),.0475))
                    point=controller.observed_target(detection.light_centers,K,np.zeros(5),fb)
                    self.assertIsNotNone(point)
                    self.assertAlmostEqual(float(np.hypot(point[0],point[2]-.928)),.35,delta=.003)
                for i in range(5):
                    stamp=i/60;fb['stamp']=stamp
                    result=controller.step(combined,stamp,stamp,K,np.zeros(5),fb,fb,'fixed')
                    self.assertFalse(result.fire)
                    self.assertIsNone(result.target_world)
                    self.assertEqual(result.reason,'no unique confident pending target')
                    self.assertEqual(result.yaw,fb['yaw'])
                    self.assertEqual(result.pitch,fb['pitch'])


if __name__=='__main__':unittest.main()
