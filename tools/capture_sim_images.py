"""Capture original ROS camera images from a separately labelled training world.

This tool programs lights and camera viewpoints for DATA COLLECTION ONLY. It does
not fire, aim at target truth, run an assessment, or claim a referee result.
Run as the same Linux user as Gazebo, after sourcing ROS and the simulator.
"""
import argparse
import json
import math
from pathlib import Path
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True, help='new session directory')
    ap.add_argument('--side', choices=['blue', 'red'], default='blue')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--frames', type=int, default=50)
    ap.add_argument('--interval', type=float, default=.10, help='minimum simulator seconds between images')
    ap.add_argument('--timeout', type=float, default=240, help='wall-clock collection timeout')
    ap.add_argument('--world-manifest', required=True)
    args = ap.parse_args()
    if args.frames < 1 or args.interval <= 0 or args.timeout <= 0:
        ap.error('frames, interval, and timeout must be positive')
    root = Path(args.output)
    if root.exists() and any(root.iterdir()):
        ap.error('Refusing to overwrite a nonempty capture session')
    world_manifest = json.loads(Path(args.world_manifest).read_text())
    if not world_manifest.get('modified_for_training'):
        ap.error('Use an explicitly marked training world, not an assessment session')
    root.mkdir(parents=True, exist_ok=True)
    (root/'images').mkdir(exist_ok=True)
    import cv2
    import numpy as np
    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, CameraInfo
    from std_msgs.msg import String
    from robomini_interfaces.msg import VisionToGimbal

    rclpy.init()
    node = Node('training_image_collector')
    if not node.has_parameter('use_sim_time'):
        node.declare_parameter('use_sim_time', True)
    node.set_parameters([Parameter('use_sim_time', value=True)])
    gimbal = node.create_publisher(VisionToGimbal, '/vision_to_gimbal', 10)
    lights = node.create_publisher(String, f'/rune/{args.side}/lights', 10)
    modes = node.create_publisher(String, f'/rune/{args.side}/mode', 10)
    log = open(root/'frames.jsonl', 'x', buffering=1)
    telemetry = open(root/'telemetry.jsonl', 'x', buffering=1)
    telemetry_kinds = set()
    info = dict(status='collecting', color=args.side, seed=args.seed,
                source='native_gazebo_camera_image_raw', modified_for_training=True,
                programmed_training_lights=True, fire_commands=False,
                programmed_all_off_hard_negatives=True,
                assessment_evidence=False, annotation_status='unlabelled',
                offline_annotation_telemetry=True,
                verified_background=False, world=world_manifest, frames=0)
    count = 0
    last_stamp = -math.inf
    first_stamp = None

    def save_status(status=None):
        if status: info['status'] = status
        info['frames'] = count
        temporary = root/'session.tmp'
        temporary.write_text(json.dumps(info, indent=2, ensure_ascii=False))
        temporary.replace(root/'session.json')

    def on_info(msg):
        info['camera'] = dict(K=list(msg.k), dist=list(msg.d), width=msg.width, height=msg.height)

    def on_image(msg):
        nonlocal count, last_stamp, first_stamp
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9
        if 'camera' not in info or telemetry_kinds != {'rune', 'launcher'}:
            return
        if stamp-last_stamp < args.interval or count >= args.frames:
            return
        enc = msg.encoding.lower()
        channels = {'bgr8':3, 'rgb8':3, 'bgra8':4, 'rgba8':4}.get(enc)
        if channels is None or msg.step < msg.width*channels:
            return
        data = np.frombuffer(msg.data, np.uint8)
        if len(data) < msg.height*msg.step:
            return
        image = data[:msg.height*msg.step].reshape(msg.height, msg.step)[:, :msg.width*channels]
        image = image.reshape(msg.height, msg.width, channels)
        if enc == 'rgb8': image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        elif enc == 'rgba8': image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        elif enc == 'bgra8': image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        name = f'{count:06d}.jpg'
        if not cv2.imwrite(str(root/'images'/name), image, [cv2.IMWRITE_JPEG_QUALITY, 96]):
            raise RuntimeError('Cannot save camera image')
        if first_stamp is None: first_stamp = stamp
        log.write(json.dumps(dict(image='images/'+name, sim_stamp_s=stamp,
                                  relative_sim_s=stamp-first_stamp))+'\n')
        last_stamp = stamp
        count += 1
        if count % 5 == 0: save_status()

    def on_telemetry(kind, msg):
        # Training labels only. This file is never consumed by the detector,
        # controller, or live aiming node. Use the plugin's ORIGINAL timestamp.
        try: data = json.loads(msg.data)
        except ValueError: return
        if not isinstance(data, dict) or 'stamp' not in data:
            return
        telemetry.write(json.dumps(dict(kind=kind, data=data,
                                       receive_sim_s=node.get_clock().now().nanoseconds*1e-9))+'\n')
        telemetry_kinds.add(kind)

    def program_scene():
        now = node.get_clock().now().nanoseconds*1e-9
        if now <= 0: return
        phase = int(now/.7) + args.seed
        pending = phase % 5
        active_count = (phase//5) % 5
        states = ['off']*5
        states[pending] = 'pending'
        for k in range(1, active_count+1): states[(pending+k)%5] = 'active'
        if phase % 6 == 0:
            states = ['off']*5  # real targets dark; glowing distractors remain
        lights.publish(String(data=json.dumps({'targets':states})))
        mode = 'small' if args.seed % 2 else 'big'
        modes.publish(String(data=json.dumps({'mode':mode, 'a':.9, 'omega':1.95, 't0':0.})))
        cmd = VisionToGimbal()
        cmd.mode = 1  # track only; never issue mode=2 (fire)
        cmd.yaw = .075*math.sin(now*.9 + args.seed)
        cmd.pitch = .16 + .055*math.sin(now*.71 + args.seed*.3)
        gimbal.publish(cmd)

    node.create_subscription(Image, '/camera/image_raw', on_image, qos_profile_sensor_data)
    node.create_subscription(CameraInfo, '/camera/camera_info', on_info, qos_profile_sensor_data)
    node.create_subscription(String, f'/rune/{args.side}/state',
                             lambda msg:on_telemetry('rune', msg), 50)
    node.create_subscription(String, f'/launcher/{args.side}/state',
                             lambda msg:on_telemetry('launcher', msg), 50)
    node.create_timer(.05, program_scene)
    began = time.monotonic()
    save_status()
    try:
        while rclpy.ok() and count < args.frames and time.monotonic()-began < args.timeout:
            rclpy.spin_once(node, timeout_sec=.1)
        info['wall_s'] = time.monotonic()-began
        save_status('complete' if count == args.frames else 'timeout')
    finally:
        log.close()
        telemetry.close()
        node.destroy_node()
        rclpy.shutdown()
    if count != args.frames:
        raise SystemExit(f'Capture incomplete: {count}/{args.frames} images; inspect session.json')


if __name__ == '__main__':
    main()
