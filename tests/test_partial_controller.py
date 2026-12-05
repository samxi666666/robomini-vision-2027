"""Image/geometry/controller regression; no target state is fed to the controller."""
import math
import unittest
import cv2
import numpy as np
from energy_aim.hybrid_detector import HybridDetector, Proposal
from energy_aim.sim_controller import SimController
from energy_aim import simulation_geometry as sg


def scene(side='blue', arms=(0, 1, 2), orientation_offset=0.):
    theta=.4;sign=-1 if side=='blue' else 1
    target=np.array([.35*math.cos(theta),sign*.116,.928+.35*math.sin(theta)])
    shot=sg.solve_ballistic(side,target)
    fb=dict(yaw=shot['yaw_rad'],pitch=shot['pitch_rad'],stamp=0.,bullet_speed=12.)
    K=sg.nominal_camera_matrix();f=np.zeros((720,1280,3),np.uint8)
    camera=sg.camera_pose(side,fb['yaw'],fb['pitch'])
    for j in arms:
        a=theta+orientation_offset+j*math.pi/2
        r=np.array([math.cos(a),0,math.sin(a)]);t=np.array([-math.sin(a),0,math.cos(a)])
        c=target+.0475*r;c[1]=sign*.128
        world=np.array([c+x*.041/2*r+y*.020/2*t for x,y in [(-1,-1),(1,-1),(1,1),(-1,1)]])
        pc=(camera['R_world_camera'].T@(world-camera['camera_world_m']).T).T
        v=(K@pc.T).T;uv=v[:,:2]/v[:,2:]
        cv2.fillConvexPoly(f,np.rint(uv).astype(np.int32),(255,64,0) if side=='blue' else (13,20,255))
    center=sg.world_point_to_pixel(target,K,side,fb['yaw'],fb['pitch'])
    box=(center[0]-80,center[1]-80,center[0]+80,center[1]+80)
    detector=HybridDetector(side,proposal_provider=lambda image:[Proposal(box,.9,'rune_plate')])
    return target,f,K,fb,detector


class PartialControllerTests(unittest.TestCase):
    def test_six_real_observations_and_time_span_before_fire(self):
        for side in ['blue','red']:
            target,f,K,fb,detector=scene(side)
            c=SimController(side,True,detector=detector)
            for i in range(6):
                stamp=i/30;fb['stamp']=stamp
                d=c.step(f,stamp,stamp,K,np.zeros(5),fb,fb,'fixed')
                self.assertEqual(d.fire,i==5)
                self.assertEqual(d.geometry_method,'source_plane_three_lamp')
                self.assertIsNone(d.pose)
                self.assertEqual(d.observed_lamp_centers.shape,(3,2))
                self.assertLess(np.linalg.norm(d.target_world-target),.004)
            self.assertEqual(c.partial_stable,0)

    def test_full_history_does_not_authorize_first_partial_frame(self):
        _,full,K,fb,detector=scene(arms=(0,1,2,3))
        _,partial,_,_,_=scene()
        c=SimController('blue',False,detector=detector)
        for i in range(8):
            t=i/30;fb['stamp']=t;c.step(full,t,t,K,np.zeros(5),fb,fb,'fixed')
        c.fire_enabled=True;fb['stamp']=.3
        d=c.step(partial,.3,.3,K,np.zeros(5),fb,fb,'fixed')
        self.assertFalse(d.fire);self.assertEqual(c.partial_stable,1)

    def test_loss_gap_and_active_two_lamps_clear_partial_confirmation(self):
        _,f,K,fb,detector=scene();_,active,_,_,_=scene(arms=(0,2))
        c=SimController('blue',True,detector=detector)
        for i in range(3):
            t=i/30;fb['stamp']=t;c.step(f,t,t,K,np.zeros(5),fb,fb,'fixed')
        fb['stamp']=.1
        d=c.step(active,.1,.1,K,np.zeros(5),fb,fb,'fixed')
        self.assertFalse(d.fire);self.assertEqual(c.partial_stable,0)
        fb['stamp']=.3
        d=c.step(f,.3,.3,K,np.zeros(5),fb,fb,'fixed')
        self.assertFalse(d.fire);self.assertEqual(c.partial_stable,1)
        fb['stamp']=.5
        d=c.step(f,.5,.5,K,np.zeros(5),fb,fb,'fixed')
        self.assertFalse(d.fire);self.assertEqual(c.partial_stable,1)

    def test_wrong_radial_orientation_is_rejected_without_fourth_point(self):
        _,f,K,fb,detector=scene(orientation_offset=.55)
        c=SimController('blue',True,detector=detector)
        for i in range(8):
            t=i/30;fb['stamp']=t
            d=c.step(f,t,t,K,np.zeros(5),fb,fb,'fixed')
            self.assertFalse(d.fire);self.assertIsNone(d.target_world)


if __name__=='__main__':unittest.main()
