"""ROS 2 Jazzy image/feedback adapter for the user-supplied robomini_sim.

No subscriptions to simulator-internal IMU, target positions or rotation truth.
Explicit rune_mode parameter selects the motion model. Referee subscriptions are
evidence-only: they cannot select targets, models, or trigger firing.
"""
import os
from collections import deque
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
import signal
from threading import Event, Lock
import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor, ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String
from robomini_interfaces.msg import VisionToGimbal, GimbalToVision, RuneState, RuneHit, ScoreBoard
from .sim_controller import SimController, needs_visual_reacquisition
from .detector_factory import create_detector
from .feedback_sync import select_capture_feedback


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
                          ('output_dir','runs/official'),('command_delay_s',.03),('rune_mode','fixed'),
                          ('detector_backend','cv'),('yolo_weights',''),('yolo_classes','rune_plate'),
                          ('yolo_conf',.25),('yolo_imgsz',640),('yolo_device','cpu'),('roi_padding',.2),('adaptive_roi',True)]:
            self.declare_parameter(key,value)
        self.side=str(self.get_parameter('side').value)
        self.vision_config={key:self.get_parameter(key).value for key in
                            ['detector_backend','yolo_weights','yolo_classes','yolo_conf',
                             'yolo_imgsz','yolo_device','roi_padding','adaptive_roi']}
        detector=create_detector(self.vision_config['detector_backend'],self.side,
                                 weights=self.vision_config['yolo_weights'],classes=self.vision_config['yolo_classes'],
                                 conf=self.vision_config['yolo_conf'],imgsz=self.vision_config['yolo_imgsz'],
                                 device=self.vision_config['yolo_device'],padding=self.vision_config['roi_padding'],
                                 adaptive_roi=self.vision_config['adaptive_roi'])
        if self.vision_config['yolo_weights']:
            self.vision_config['weights_sha256']=hashlib.sha256(
                Path(self.vision_config['yolo_weights']).expanduser().read_bytes()).hexdigest()
        self.controller=SimController(self.side,bool(self.get_parameter('fire_enabled').value),
                                     float(self.get_parameter('command_delay_s').value),detector=detector)
        self.show=bool(self.get_parameter('show').value)
        self.session_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8]
        self.out=Path(str(self.get_parameter('output_dir').value))/self.session_id
        self.out.mkdir(parents=True,exist_ok=False)
        self.log=open(self.out/'events.jsonl','x',buffering=1);self.log_lock=Lock()
        self.K=None;self.dist=None;self.size=None;self.feedback=deque(maxlen=300)
        self.last_referee=None;self.last_image_time=-1e9;self.writer=None;self.frames=0
        self.display_frame=None;self.processing_sim_s=0.
        self.samples=set()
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
                   vision_config=self.vision_config,
                   simulator_commit=os.environ.get('ROBOMINI_CHECKED_REF'),
                   scene=os.environ.get('ROBOMINI_SCENE','unspecified'),
                   dds_profile=Path(os.environ.get('FASTRTPS_DEFAULT_PROFILES_FILE','')).name)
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
        current=feedback_snapshot[-1]
        nearest_capture=min(feedback_snapshot,key=lambda f:abs(f['stamp']-stamp))
        capture=select_capture_feedback(feedback_snapshot,stamp)
        if capture is None:
            self.send(current['yaw'],current['pitch']);return
        if abs(capture['stamp']-stamp)>.15:
            self.send(current['yaw'],current['pitch']);return
        def feedback_pose_record(value):
            if value is None:return None
            return dict(stamp=float(value['stamp']),yaw=float(value['yaw']),
                        pitch=float(value['pitch']),q=list(value['q']) if value.get('q') is not None else None)
        sync=capture.get('_sync',{})
        raw_bracket_feedback=None
        if sync.get('bracket_stamps_s') is not None:
            raw_bracket_feedback=[]
            for endpoint in sync['bracket_stamps_s']:
                matches=[f for f in feedback_snapshot if abs(float(f['stamp'])-endpoint)<=1e-9]
                raw_bracket_feedback.append(feedback_pose_record(matches[-1] if matches else None))
        try:
            decision=self.controller.step(frame,stamp,now,self.K,self.dist,capture,current,mode)
        except (ValueError,cv2.error,RuntimeError,ImportError,OSError) as e:
            self.send(current['yaw'],current['pitch']);self.write('rejected',reason=str(e));return
        # After a target switch the new lamp may be outside the current view.
        # Recenter after a short visual loss, without using referee target state.
        if needs_visual_reacquisition(decision):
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
        if str(self.get_parameter('rune_mode').value)!=mode:
            decision.yaw=latest['yaw'];decision.pitch=latest['pitch']
            decision.yaw_vel=decision.pitch_vel=0.;decision.fire=False
            decision.reason='mode changed during processing; hold'
        elif invalid:
            decision.yaw=latest['yaw'];decision.pitch=latest['pitch']
            decision.yaw_vel=decision.pitch_vel=0.;decision.fire=False
            decision.reason='expired during processing; hold'
        elif delay_mismatch:
            decision.fire=False;decision.reason='processing delay adapting; tracking only'
        elif max(abs(decision.yaw-latest['yaw']),abs(decision.pitch-latest['pitch']))>np.radians(.8):
            decision.fire=False
        decision.fire=self.send(decision.yaw,decision.pitch,decision.fire,decision.yaw_vel,decision.pitch_vel)
        view=self.controller.detector.annotate(frame,decision.detections)
        pose=decision.pose
        line=f'{mode}: {decision.reason}  yaw={np.degrees(decision.yaw):+.2f} pitch={np.degrees(decision.pitch):+.2f}'
        # Shade the telemetry header so all text is readable on a bright sky.
        header=view[:77, :min(view.shape[1], 890)]
        cv2.addWeighted(header,.26,np.full_like(header,(43,30,18)),.74,0,dst=header)
        cv2.putText(view,line,(12,24),cv2.FONT_HERSHEY_SIMPLEX,.48,(240,240,240),1)
        cv2.putText(view,'Image-based targeting; explicit mode; referee evidence only',(12,46),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,210,255),1)
        if pose is not None:
            cv2.putText(view,f'PnP xyz(m)={np.round(pose.tvec,3)} RMS={pose.reprojection_error:.2f}px',
                        (12,68),cv2.FONT_HERSHEY_SIMPLEX,.46,(240,240,240),1)
        elif decision.geometry_method=='source_plane_three_lamp':
            cv2.putText(view,f'PLANE3: 3 observed lamps; residual={decision.partial_residual_m*1000:.1f}mm',
                        (12,68),cv2.FONT_HERSHEY_SIMPLEX,.46,(0,220,255),1)
        if self.writer is None:
            self.writer=cv2.VideoWriter(str(self.out/'annotated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,
                                       (msg.width,msg.height))
        if not self.writer.isOpened():
            self.write('recording_error',reason='cannot open annotated.mp4')
            raise RuntimeError('Cannot open video output in '+str(self.out))
        self.writer.write(view)
        self.write('frame',video_index=self.frames,image_stamp_s=stamp,
                   proposal_view=getattr(self.controller.detector,'view_mode','raw'),
                   sector_candidates=int(getattr(self.controller.detector,'sector_count',0)),
                   vetoed_pairs=int(getattr(self.controller.detector,'pair_vetoes',0)),
                   roi_recoveries=int(getattr(self.controller.detector,'recovered_count',0)),mode=mode,yaw_rad=decision.yaw,pitch_rad=decision.pitch,
                   current_yaw_rad=current['yaw'],current_pitch_rad=current['pitch'],fire_request=decision.fire,
                   capture_feedback_sync=sync,
                   paired_capture_feedback=feedback_pose_record(capture),
                   nearest_capture_feedback=feedback_pose_record(nearest_capture),
                   raw_bracket_feedback=raw_bracket_feedback,
                   yaw_vel_rad_s=decision.yaw_vel,pitch_vel_rad_s=decision.pitch_vel,
                   processing_sim_s=elapsed,
                   detector_backend=self.vision_config['detector_backend'],
                   roi_count=len(getattr(self.controller.detector,'last_rois',[])),
                   reason=decision.reason,flight_time_s=decision.flight_time,
                   pending_count=sum(d.state=='pending' for d in decision.detections),
                   partial_pending_count=sum(d.state=='partial_pending' for d in decision.detections),
                   geometry_method=decision.geometry_method,
                   observed_lamp_centers_px=None if decision.observed_lamp_centers is None else decision.observed_lamp_centers.tolist(),
                   partial_residual_m=decision.partial_residual_m,
                   motion_reset_count=self.controller.tracker.reset_count,
                   motion_reset_reason=self.controller.tracker.last_reset_reason,
                   motion_observation_accepted=self.controller.tracker.last_update_accepted,
                   motion_update_reason=self.controller.tracker.last_update_reason,
                   motion_rejected_observations=self.controller.tracker.rejected_observations,
                   motion_prediction=self.controller.tracker.prediction_diagnostics,
                   target_world_m=None if decision.target_world is None else decision.target_world.tolist(),
                   pnp_tvec_m=None if pose is None else pose.tvec.tolist(),
                   pnp_rvec_rad=None if pose is None else pose.rvec.tolist(),
                   reprojection_px=None if pose is None else pose.reprojection_error)
        if mode in ('fixed','random_fixed','small','big') and mode not in self.samples and decision.detections:
            name=f'{mode}_{self.frames:05d}.png'
            if cv2.imwrite(str(self.out/name),frame,[cv2.IMWRITE_PNG_COMPRESSION,1]):
                self.samples.add(mode)
        self.frames+=1
        debug=Image();debug.header=msg.header;debug.height=msg.height;debug.width=msg.width
        debug.encoding='bgr8';debug.step=msg.width*3;debug.data=view.tobytes();self.debug_pub.publish(debug)
        self.status_pub.publish(String(data=line))
        self.display_frame=view

    def close(self):
        if self.feedback and rclpy.ok():self.send(self.feedback[-1]['yaw'],self.feedback[-1]['pitch'])
        if self.writer:self.writer.release()
        self.log.close()
        if self.show:cv2.destroyAllWindows()


def main(args=None):
    # Drain pending callbacks before closing the context on Ctrl-C.
    # rclpy's default interrupt handler invalidates publishers immediately.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node=None;executor=None
    stop_requested = Event()
    def stop(signum, frame):
        stop_requested.set()
    old_handlers = {sig:signal.signal(sig, stop) for sig in (signal.SIGINT,signal.SIGTERM)}
    try:
        node=AimNode();executor=MultiThreadedExecutor(num_threads=2);executor.add_node(node)
        while rclpy.ok() and not stop_requested.is_set():
            executor.spin_once(timeout_sec=.02)
            if node.show and node.display_frame is not None:
                cv2.imshow('ROBOMINI visual aiming',node.display_frame)
                if cv2.waitKey(1)&255==ord('q'):break
    except (KeyboardInterrupt, ExternalShutdownException):pass
    finally:
        if executor:executor.shutdown(wait_for_threads=True)
        if node:node.close();node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    main()
