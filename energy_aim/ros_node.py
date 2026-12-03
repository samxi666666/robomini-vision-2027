"""ROS 2 Jazzy image/feedback adapter for the user-supplied robomini_sim.

No subscriptions to simulator-internal IMU, target positions or rotation truth.
Explicit rune_mode parameter selects the motion model. Referee subscriptions are
evidence-only: they cannot select targets, models, or trigger firing.
"""
from collections import deque
import json
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
from threading import Lock
import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String
from robomini_interfaces.msg import VisionToGimbal, GimbalToVision, RuneState, RuneHit, ScoreBoard
from .sim_controller import SimController
from .detector import annotate


def image_to_bgr(msg):
    channels={'rgb8':3,'bgr8':3,'rgba8':4,'bgra8':4,'mono8':1}.get(msg.encoding.lower())
    if channels is None:raise ValueError('Unsupported image encoding '+msg.encoding)
    if msg.step<msg.width*channels:raise ValueError('Invalid image stride')
    array=np.frombuffer(msg.data,dtype=np.uint8)
    if array.size<msg.height*msg.step:raise ValueError('Truncated image data')
    array=array[:msg.height*msg.step].reshape(msg.height,msg.step)[:,:msg.width*channels]
    array=array.reshape(msg.height,msg.width,channels)
    enc=msg.encoding.lower()
    if enc=='rgb8':return cv2.cvtColor(array,cv2.COLOR_RGB2BGR)
    if enc=='rgba8':return cv2.cvtColor(array,cv2.COLOR_RGBA2BGR)
    if enc=='bgra8':return cv2.cvtColor(array,cv2.COLOR_BGRA2BGR)
    if enc=='mono8':return cv2.cvtColor(array,cv2.COLOR_GRAY2BGR)
    return array.copy()


class AimNode(Node):
    def __init__(self):
        super().__init__('robomini_aim')
        for key,value in [('side','blue'),('fire_enabled',False),('show',True),
                          ('output_dir','runs/official'),('command_delay_s',.03),('rune_mode','fixed')]:
            self.declare_parameter(key,value)
        self.side=str(self.get_parameter('side').value)
        self.controller=SimController(self.side,bool(self.get_parameter('fire_enabled').value),
                                     float(self.get_parameter('command_delay_s').value))
        self.show=bool(self.get_parameter('show').value)
        self.session_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8]
        self.out=Path(str(self.get_parameter('output_dir').value))/self.session_id
        self.out.mkdir(parents=True,exist_ok=False)
        self.log=open(self.out/'events.jsonl','x',buffering=1);self.log_lock=Lock()
        self.K=None;self.dist=None;self.size=None;self.feedback=deque(maxlen=300)
        self.last_referee=None;self.last_image_time=-1e9;self.writer=None;self.frames=0
        self.display_frame=None;self.processing_sim_s=0.
        self.lost_since=None
        self.pub=self.create_publisher(VisionToGimbal,'/vision_to_gimbal',10)
        self.debug_pub=self.create_publisher(Image,'/vision/debug_image',qos_profile_sensor_data)
        self.status_pub=self.create_publisher(String,'/vision/status',10)
        # Best-effort subscriptions also accept reliable publishers; keep only fresh frames.
        image_qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
        # Keep time/feedback/watchdog callbacks live while image processing runs.
        self.image_group=MutuallyExclusiveCallbackGroup()
        self.create_subscription(Image,'/camera/image_raw',self.on_image,image_qos,callback_group=self.image_group)
        self.create_subscription(CameraInfo,'/camera/camera_info',self.on_info,qos_profile_sensor_data)
        self.create_subscription(GimbalToVision,'/gimbal_to_vision',self.on_feedback,50)
        self.create_subscription(RuneState,'/rune/state',self.on_mode,10)
        self.create_subscription(RuneHit,'/rune/hit',self.on_hit,100)
        self.create_subscription(ScoreBoard,'/score',self.on_score,10)
        self.create_timer(.05,self.watchdog)
        self.last_score=None
        self.last_score_logged=-1e9
        self.write('start',session_id=self.session_id,side=self.side,fire_enabled=self.controller.fire_enabled,
                   rune_mode=str(self.get_parameter('rune_mode').value),
                   simulator_commit='7cb65610682e4e8ed74bf958864138d2b225c704')
        self.get_logger().info('Visual controller ready; fire_enabled='+str(self.controller.fire_enabled))

    def now_s(self):return self.get_clock().now().nanoseconds*1e-9

    def write(self,event,**data):
        with self.log_lock:
            self.log.write(json.dumps(dict(event=event,sim_time_s=self.now_s(),**data),ensure_ascii=False)+'\n')

    def on_info(self,msg):
        self.K=np.array(msg.k,float).reshape(3,3)
        self.dist=np.array(msg.d if len(msg.d) else [0.]*5,float)
        self.size=(msg.width,msg.height)

    def on_feedback(self,msg):
        self.feedback.append(dict(stamp=self.now_s(),yaw=float(msg.yaw),pitch=float(msg.pitch),
                                  q=list(msg.q),bullet_speed=float(msg.bullet_speed),
                                  bullet_count=int(msg.bullet_count)))

    def on_mode(self,msg):
        # Evidence only. No value here is read by on_image/SimController.
        state=(str(msg.mode),int(msg.round),tuple(int(x) for x in msg.target_states))
        if state!=self.last_referee:
            self.write('referee_state',mode=state[0],round=state[1],target_states=list(state[2]))
            self.last_referee=state

    def on_hit(self,msg):
        self.write('referee_hit',valid=bool(msg.valid),target=int(msg.target),ball=msg.ball,
                   score=int(msg.score),hit_time_s=msg.stamp.sec+msg.stamp.nanosec*1e-9)

    def on_score(self,msg):
        state=(int(msg.total),tuple(int(x) for x in msg.mode_hits),int(msg.penalty),int(msg.balls_fired))
        if state!=self.last_score or self.now_s()-self.last_score_logged>=.5:
            self.write('score',total=state[0],mode_hits=list(state[1]),penalty=state[2],balls_fired=state[3])
            self.last_score=state
            self.last_score_logged=self.now_s()

    def send(self,yaw,pitch,fire=False,yaw_vel=0.,pitch_vel=0.):
        # Runtime parameter is the final gate, even if changed during computation.
        fire=fire and bool(self.get_parameter('fire_enabled').value)
        msg=VisionToGimbal();msg.mode=2 if fire else 1
        msg.yaw=float(yaw);msg.pitch=float(pitch)
        msg.yaw_vel=float(yaw_vel);msg.pitch_vel=float(pitch_vel)
        # Acceleration feedforwards remain zero; hold commands also clear velocity.
        self.pub.publish(msg)
        return bool(fire)

    def watchdog(self):
        if not self.feedback:return
        current=self.feedback[-1]
        if self.now_s()-self.last_image_time>.25:
            # mode=0 is NOT a stop in this simulator. Hold actual feedback pose.
            self.send(current['yaw'],current['pitch'])

    def on_image(self,msg):
        if self.K is None or not self.feedback:return
        mode=str(self.get_parameter('rune_mode').value)
        self.controller.fire_enabled=bool(self.get_parameter('fire_enabled').value)
        self.controller.command_delay=float(self.get_parameter('command_delay_s').value)+self.processing_sim_s
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        now=self.now_s()
        if self.size!=(msg.width,msg.height):return
        try:frame=image_to_bgr(msg)
        except ValueError as e:
            self.get_logger().error(str(e));return
        self.last_image_time=now
        feedback_snapshot=list(self.feedback)
        capture=min(feedback_snapshot,key=lambda f:abs(f['stamp']-stamp))
        current=feedback_snapshot[-1]
        if abs(capture['stamp']-stamp)>.15:
            self.send(current['yaw'],current['pitch']);return
        try:
            decision=self.controller.step(frame,stamp,now,self.K,self.dist,capture,current,mode)
        except (ValueError,cv2.error) as e:
            self.send(current['yaw'],current['pitch']);self.write('rejected',reason=str(e));return
        # After a target switch the new lamp may be outside the current view.
        # Recenter after a short visual loss, without using referee target state.
        if decision.reason=='no unique confident pending target':
            if self.lost_since is None:self.lost_since=now
            if now-self.lost_since>=.35:
                decision.yaw=0.;decision.pitch=.18
                decision.yaw_vel=decision.pitch_vel=0.;decision.fire=False
                decision.reason='visual loss; recentering search view'
        else:
            self.lost_since=None
        finished=self.now_s();latest=self.feedback[-1]
        elapsed=max(0.,finished-now)
        predicted_compute=self.processing_sim_s
        self.processing_sim_s=.7*self.processing_sim_s+.3*elapsed
        # A slow frame cannot reuse an old fire permission. ROS clock/feedback
        # continue updating in the other executor thread during this calculation.
        invalid=(finished-stamp>.25 or finished-latest['stamp']>.2 or finished<stamp-.05)
        delay_mismatch=abs(elapsed-predicted_compute)>.04
        if invalid:
            decision.yaw=latest['yaw'];decision.pitch=latest['pitch']
            decision.yaw_vel=decision.pitch_vel=0.;decision.fire=False
            decision.reason='expired during processing; hold'
        elif delay_mismatch:
            decision.fire=False;decision.reason='processing delay adapting; tracking only'
        elif max(abs(decision.yaw-latest['yaw']),abs(decision.pitch-latest['pitch']))>np.radians(.8):
            decision.fire=False
        decision.fire=self.send(decision.yaw,decision.pitch,decision.fire,decision.yaw_vel,decision.pitch_vel)
        view=annotate(frame,decision.detections)
        pose=decision.pose
        line=f'{mode}: {decision.reason}  yaw={np.degrees(decision.yaw):+.2f} pitch={np.degrees(decision.pitch):+.2f}'
        cv2.putText(view,line,(12,24),cv2.FONT_HERSHEY_SIMPLEX,.48,(240,240,240),1)
        cv2.putText(view,'Image-based targeting; explicit mode; referee evidence only',(12,46),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,210,255),1)
        if pose is not None:
            cv2.putText(view,f'PnP xyz(m)={np.round(pose.tvec,3)} RMS={pose.reprojection_error:.2f}px',
                        (12,68),cv2.FONT_HERSHEY_SIMPLEX,.46,(240,240,240),1)
        if self.writer is None:
            self.writer=cv2.VideoWriter(str(self.out/'annotated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,
                                       (msg.width,msg.height))
        if self.writer.isOpened():self.writer.write(view)
        debug=Image();debug.header=msg.header;debug.height=msg.height;debug.width=msg.width
        debug.encoding='bgr8';debug.step=msg.width*3;debug.data=view.tobytes();self.debug_pub.publish(debug)
        self.status_pub.publish(String(data=line))
        self.write('frame',image_stamp_s=stamp,mode=mode,yaw_rad=decision.yaw,pitch_rad=decision.pitch,
                   current_yaw_rad=current['yaw'],current_pitch_rad=current['pitch'],fire_request=decision.fire,
                   yaw_vel_rad_s=decision.yaw_vel,pitch_vel_rad_s=decision.pitch_vel,
                   processing_sim_s=elapsed,
                   reason=decision.reason,flight_time_s=decision.flight_time,
                   pending_count=sum(d.state=='pending' for d in decision.detections),
                   target_world_m=None if decision.target_world is None else decision.target_world.tolist(),
                   pnp_tvec_m=None if pose is None else pose.tvec.tolist(),
                   pnp_rvec_rad=None if pose is None else pose.rvec.tolist(),
                   reprojection_px=None if pose is None else pose.reprojection_error)
        self.display_frame=view
        self.frames+=1

    def close(self):
        if self.feedback:self.send(self.feedback[-1]['yaw'],self.feedback[-1]['pitch'])
        if self.writer:self.writer.release()
        self.log.close()
        if self.show:cv2.destroyAllWindows()


def main(args=None):
    rclpy.init(args=args);node=None;executor=None
    try:
        node=AimNode();executor=MultiThreadedExecutor(num_threads=2);executor.add_node(node)
        while rclpy.ok():
            executor.spin_once(timeout_sec=.02)
            if node.show and node.display_frame is not None:
                cv2.imshow('ROBOMINI visual aiming',node.display_frame)
                if cv2.waitKey(1)&255==ord('q'):break
    except KeyboardInterrupt:pass
    finally:
        if executor:executor.shutdown(wait_for_threads=True)
        if node:node.close();node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
