"""Run the supplied unmodified ROBOMINI ping-pong simulation in isolated sessions."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

import cv2
from check_evidence import assess_events
from energy_aim.onnx_detector import OnnxProposals

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / 'models/rune_plate_harsh_v1.onnx'
COMPLEX = ROOT / 'scenes/training_world_81.sdf'
FILES = ROOT / 'config/simulator_files.json'


def check_files(sim):
    spec = json.loads(FILES.read_text(encoding='utf-8'))
    for name, digest in spec['upstream_files'].items():
        if hashlib.sha256((sim/name).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Simulator differs from the recorded version: '+name)
    for path, key in ((COMPLEX, 'complex_world_sha256'), (WEIGHTS, 'onnx_sha256')):
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec[key]:
            raise RuntimeError('Unexpected content: '+path.name)
    return spec


def stop(proc):
    if proc.poll() is None:
        for sig, timeout in ((signal.SIGINT, 20), (signal.SIGTERM, 8), (signal.SIGKILL, 5)):
            try:
                os.killpg(proc.pid, sig)
                proc.wait(timeout=timeout)
                return
            except ProcessLookupError:
                return
            except subprocess.TimeoutExpired:
                continue


def run(sim, scene, spec):
    token = uuid.uuid4().hex[:8]
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    dest = ROOT/'runs'/f'{scene}_{stamp}_{token}'
    dest.mkdir(parents=True)
    world = COMPLEX if scene == 'complex' else sim/'worlds/robomini.sdf'
    domain = str(30 + int(token, 16) % 60)
    env = dict(os.environ, ROS_DOMAIN_ID=domain, GZ_PARTITION='cup_'+token,
               ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST', ROBOMINI_ASSESSMENT_DIR=str(dest),
               ROBOMINI_SCENE=scene, ROBOMINI_CHECKED_REF=spec['reference_commit'])
    print(f'{scene} | {dest} | ROS domain {domain}', flush=True)
    children = []
    def start(name, args):
        with (dest/(name+'.log')).open('wb') as stream:
            p = subprocess.Popen(args, cwd=ROOT, env=env, stdout=stream,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        children.append(p)
        return p
    try:
        simproc = start('gazebo', ['ros2','launch','robomini_sim','sim.launch.py','side:=blue',
            'world:='+str(world), 'gui:=false','render_backend:=cpu','auto_advance:=false',
            'control_mode:=auto','ammo_mode:=unlimited','partition:='+env['GZ_PARTITION']])
        node = start('vision', [sys.executable,'-m','energy_aim.ros_node','--ros-args',
            '-p','use_sim_time:=true','-p','side:=blue','-p','show:=false',
            '-p','fire_enabled:=false','-p','rune_mode:=fixed','-p','detector_backend:=yolo-roi',
            '-p','yolo_weights:='+str(WEIGHTS),'-p','yolo_device:=cpu','-p','output_dir:='+str(dest)])
        runner = start('stages', [sys.executable,'-u',str(ROOT/'tools/stages.py')])
        until = time.monotonic() + 3900
        while runner.poll() is None:
            if simproc.poll() is not None or node.poll() is not None:
                raise RuntimeError(f'Simulator or vision node exited early, see {dest}')
            if time.monotonic() > until:
                raise RuntimeError(f'Simulation wall timeout, see {dest}')
            time.sleep(.25)
        if runner.returncode != 0:
            raise RuntimeError(f'Stage test failed, see {dest}/stages.log')
        time.sleep(.65)
    finally:
        for proc in reversed(children):
            stop(proc)
    logs = list(dest.glob('*/events.jsonl'))
    if len(logs) != 1:
        raise RuntimeError('Expected a single events file')
    rows = [json.loads(line) for line in logs[0].read_text().splitlines()]
    report = assess_events(rows)
    frames = [row['video_index'] for row in rows if row['event']=='frame']
    cap = cv2.VideoCapture(str(logs[0].with_name('annotated.mp4')))
    decoded = 0
    while cap.read()[0]:
        decoded += 1
    cap.release()
    report.update(decoded_frames=decoded, logged_frames=len(frames), scene=scene,
                  contiguous_video=(decoded > 0 and frames == list(range(decoded))))
    (dest/'verification.json').write_text(json.dumps(report, indent=2)+'\n')
    if not report['contiguous_video'] or len(report['sessions']) != 1 or not report['all_four_modes_supported']:
        raise RuntimeError(f'Incomplete evidence, see {dest}/verification.json')
    print(scene+' | four modes verified | '+str(decoded)+' frames', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', choices=['simple','complex','both'])
    args = parser.parse_args()
    sim = Path(os.environ['ROBOMINI_SIM_ROOT']).resolve()
    spec = check_files(sim)
    OnnxProposals(WEIGHTS)._load()
    for scene in (['simple','complex'] if args.scene=='both' else [args.scene]):
        run(sim, scene, spec)
