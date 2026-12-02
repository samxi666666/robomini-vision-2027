"""Image-driven toy rehearsal. NOT the organizer's simulation or assessment evidence.

Known demo camera/plane calibration is shared; target state, phase, speed parameters
and hit coordinates remain inside the environment. The controller receives pixels.
Ideal gimbal + fixed-delay point impact are toy assumptions; no real ballistics.
"""
import argparse
import json
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from energy_aim.detector import Detector, annotate
from energy_aim.geometry import estimate_pose, aim_angles
from energy_aim.motion import PhaseTracker

K = np.array([[900.,0,640],[0,900.,360],[0,0,1]])
R_BC = np.array([[0.,0,1],[-1,0,0],[0,-1,0]])
DEPTH, ORBIT, ARM = 2., .35, .05  # Demo meters, NOT official light dimensions.
FPS, DELAY = 30, .15
SIZE = (1280,720)

def demo_config():
    return dict(demonstration_only=True,image_size=list(SIZE),K=K.tolist(),dist=[0]*5,
                arm_radius_m=ARM,R_base_camera=R_BC.tolist(),t_base_camera_m=[0,0,0],
                note='Synthetic camera, frontal plane, equal perpendicular arms; never use as real calibration.')

def project(point):
    p=K@np.asarray(point)
    return p[:2]/p[2]

class ToyEnvironment:
    def __init__(self,mode,seed,color):
        self.mode,self.color=mode,color
        self.rng=np.random.default_rng(seed)
        self.a=self.rng.uniform(.780,1.045)
        self.omega=self.rng.uniform(1.884,2.)
        self.phi=self.rng.uniform(-math.pi,math.pi)
        self.direction=int(self.rng.choice([-1,1]))
        self.activated=set();self.pending=int(self.rng.integers(5))
        self.since=0.;self.shots=[];self.fired=0;self.hits=[]

    def angle(self,t):
        if self.mode in ('fixed','random'):return .17
        if self.mode=='small':return .17+self.direction*math.pi/3*t
        return .17+self.direction*((2.090-self.a)*t+self.a/self.omega*
                                  (math.cos(self.phi)-math.cos(self.omega*t+self.phi)))

    def target_point(self,t,idx):
        theta=self.angle(t)+idx*2*math.pi/5
        return np.array([ORBIT*math.cos(theta),ORBIT*math.sin(theta),DEPTH])

    def next_target(self,t):
        choices=[i for i in range(5) if i not in self.activated]
        self.pending=int(self.rng.choice(choices)) if choices else None
        self.since=t

    def step(self,t):
        remaining=[]
        for arrival,point in self.shots:
            if arrival>t+1e-8:
                remaining.append((arrival,point));continue
            if self.pending is not None:
                # Pure point impact on toy plane. 25mm is a DEMO tolerance.
                miss=float(np.linalg.norm(point[:2]-self.target_point(arrival,self.pending)[:2]))
                if miss < .025:
                    self.hits.append(dict(time_s=arrival,target=self.pending,error_m=miss))
                    self.activated.add(self.pending);self.next_target(t)
        self.shots=remaining
        if self.pending is not None and self.mode!='fixed' and t-self.since>=3.:
            self.next_target(t)

    def fire_angles(self,t,yaw_deg,pitch_deg):
        # Command only supplies angles. Hit evaluation reads environment state.
        y,p=map(math.radians,(yaw_deg,pitch_deg))
        base=np.array([math.cos(p)*math.cos(y),math.cos(p)*math.sin(y),math.sin(p)])
        ray=R_BC.T@base
        if ray[2] <= 0:return
        self.shots.append((t+DELAY,ray*(DEPTH/ray[2])));self.fired+=1

    def render(self,t):
        img=np.full((SIZE[1],SIZE[0],3),18,np.uint8)
        c=tuple(np.rint(project([0,0,DEPTH])).astype(int))
        cv2.circle(img,c,round(ORBIT*K[0,0]/DEPTH),(45,45,45),1)
        ink=(255,60,30) if self.color=='blue' else (30,40,255)
        for i in range(5):
            point=self.target_point(t,i);center=project(point)
            cv2.line(img,c,tuple(np.rint(center).astype(int)),(60,60,60),3)
            cv2.circle(img,tuple(np.rint(center).astype(int)),42,(38,38,38),-1)
            theta=self.angle(t)+i*2*math.pi/5
            # Two active bars lie tangentially, as local left/right.
            lights=range(4) if i==self.pending else (1,3) if i in self.activated else ()
            for j in lights:
                angle=theta+j*math.pi/2
                center3=point+ARM*np.array([math.cos(angle),math.sin(angle),0])
                q=project(center3)
                rect=(tuple(q.astype(float)),(14.,5.),math.degrees(angle))
                cv2.fillConvexPoly(img,np.rint(cv2.boxPoints(rect)).astype(np.int32),ink)
        return img

def run(mode,seed,color,out=None,video=None):
    env=ToyEnvironment(mode,seed,color);detector=Detector(color);tracker=PhaseTracker()
    last_fire=-10.;stable=0;valid_pose=0;frames=0;previous_center=None
    writer=None;raw_writer=None
    if video:
        writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),FPS,SIZE)
        if not writer.isOpened():raise RuntimeError('Could not create rehearsal video')
        raw_writer=cv2.VideoWriter(str(video.with_name(video.stem+'_raw.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),FPS,SIZE)
        if not raw_writer.isOpened():raise RuntimeError('Could not create raw rehearsal video')
    try:
        for frame_id in range(30*FPS):
            t=frame_id/FPS;env.step(t)
            image=env.render(t);detections=detector.detect(image)
            if raw_writer:raw_writer.write(image)
            targets=[d for d in detections if d.state=='pending' and d.confidence>=.8]
            state='waiting for unique target';angles=None
            if len(targets)==1:
                det=targets[0]
                stable=stable+1 if previous_center is not None and np.linalg.norm(det.center-previous_center)<30 else 1
                previous_center=det.center.copy()
                pose=estimate_pose(det.light_centers,K,np.zeros(5),ARM)
                if pose is not None:
                    valid_pose+=1;point=pose.tvec.reshape(3)
                    # Plane calibration is known here, analogous to a measured real plane.
                    observed=math.atan2(point[1],point[0]);tracker.update(t,observed)
                    if mode in ('fixed','random'):
                        prediction=observed
                    else:
                        model=tracker.predict(DELAY,mode=mode)
                        prediction=model['angle_rad'] if model is not None else None
                    if prediction is not None:
                        target=np.array([ORBIT*math.cos(prediction),ORBIT*math.sin(prediction),DEPTH])
                        angles=aim_angles(target,R_BC,np.zeros(3),0.,0.)
                        state=f"dyaw {angles['delta_yaw_deg']:+.2f} dpitch {angles['delta_pitch_deg']:+.2f} deg"
                        if stable>=3 and t-last_fire>=.45 and not env.shots:
                            env.fire_angles(t,angles['yaw_deg'],angles['pitch_deg']);last_fire=t
                    else:state='collecting motion history'
            else:
                stable=0;previous_center=None
            view=annotate(image,detections)
            cv2.putText(view,'SYNTHETIC TOY REHEARSAL - NOT OFFICIAL ASSESSMENT',(20,32),
                        cv2.FONT_HERSHEY_SIMPLEX,.7,(0,210,255),2)
            cv2.putText(view,f'{mode}   t={t:.2f}s   toy hits={len(env.activated)}/5   shots={env.fired}',
                        (20,65),cv2.FONT_HERSHEY_SIMPLEX,.65,(230,230,230),2)
            cv2.putText(view,state,(20,96),cv2.FONT_HERSHEY_SIMPLEX,.6,(230,230,230),1)
            cv2.putText(view,'Ideal gimbal, known frontal plane, 150ms point impact; demo dimensions',
                        (20,690),cv2.FONT_HERSHEY_SIMPLEX,.5,(170,170,170),1)
            if writer:writer.write(view)
            if out and frame_id==FPS:
                cv2.imwrite(str(out/f'{mode}_preview.png'),view)
            frames+=1
            if len(env.activated)==5:
                if writer:
                    for _ in range(FPS):writer.write(view)
                break
    finally:
        if writer:writer.release()
        if raw_writer:raw_writer.release()
    return dict(mode=mode,seed=seed,color=color,synthetic_only=True,official_pass=False,
                completed=len(env.activated)==5,toy_hits=len(env.activated),shots=env.fired,
                elapsed_s=round((frames-1)/FPS,3),valid_pose_frames=valid_pose,frames=frames,
                hits=env.hits)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',default='runs/rehearsal')
    ap.add_argument('--seeds',default='7',help='comma-separated deterministic test seeds')
    ap.add_argument('--video',action='store_true')
    ap.add_argument('--color',choices=['blue','red'],default='blue')
    args=ap.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    Path('config').mkdir(exist_ok=True)
    Path('config/demo.json').write_text(json.dumps(demo_config(),indent=2))
    results=[]
    for seed in map(int,args.seeds.split(',')):
        for mode in ['fixed','random','small','big']:
            r=run(mode,seed,args.color,out,
                  out/f'{mode}_seed{seed}.mp4' if args.video else None)
            results.append(r);print(json.dumps({k:v for k,v in r.items() if k!='hits'}),flush=True)
    (out/'results.json').write_text(json.dumps(results,indent=2))
    if not all(r['completed'] for r in results):raise SystemExit(1)

if __name__=='__main__':main()
