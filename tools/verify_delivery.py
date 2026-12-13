"""Offline, read-only audit of the bundled ROBOMINI session evidence."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
from check_evidence import MODES, assess_events

ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def check_scene(root, scene, spec):
    folder = root / scene
    log = folder / 'events.jsonl'
    video = folder / 'annotated.mp4'
    rows = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines() if line.strip()]
    starts = [r for r in rows if r['event']=='start']
    require(len(starts)==1 and starts[0]['scene']==scene and rows[0]==starts[0], 'session identity mismatch')
    h = starts[0]
    require(h['simulator_commit']==spec['reference_commit'], 'unexpected simulator version')
    require(h['vision_config']['weights_sha256']==spec['onnx_sha256'], 'unexpected model recorded')
    report = assess_events(rows)
    require(len(report['sessions'])==1 and report['all_four_modes_supported'], 'four modes not confirmed')
    segments = report['sessions'][0]['segments']
    matches = [s for s in segments if s['evidence_supported']]
    require(tuple(s['mode'] for s in matches) == MODES, 'unexpected order or duplicate completed round')
    frames = [r for r in rows if r['event']=='frame']
    require(not any(r['event']=='recording_error' for r in rows), 'recording errors')
    cap = cv2.VideoCapture(str(video))
    count = 0
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            require(img.shape[:2]==(720,1280),'video must be 720p')
            count += 1
    finally:
        cap.release()
    require(count>0 and [r['video_index'] for r in frames]==list(range(count)), 'video index mismatch')
    status = json.loads((folder/'status.json').read_text(encoding='utf-8'))
    final = [r for r in rows if r['event']=='score'][-1]
    require(status['status']=='all_four_completed' and status['visual_pressure_world']==(scene=='complex'),
            'scene or completion status mismatch')
    require(all(final[k]==status['score'][k] for k in ('mode_hits','total','penalty','balls_fired')),
            'score snapshot mismatch')
    require(final['mode_hits']==[5,5,5,5], 'unexpected counters')
    require(len({r['mode'] for r in frames})==4, 'missing video stage')
    return dict(session_id=h['session_id'], side=h['side'], video_sha256=digest(video),
                events_sha256=digest(log), verified_frames=count, vision_config=h['vision_config'],
                dds_profile=h['dds_profile'], score=status['score'], stages=matches,
                recoveries=sum(r['roi_recoveries'] for r in frames),
                frame_geometry_counts=dict(Counter(r['geometry_method'] for r in frames)),
                last_sim_time_s=rows[-1]['sim_time_s'])


def verify(root):
    spec = json.loads((ROOT/'config/simulator_files.json').read_text())
    require(digest(ROOT/'models/rune_plate_harsh_v1.onnx') == spec['onnx_sha256'], 'unexpected model')
    require(digest(ROOT/'scenes/training_world_81.sdf') == spec['complex_world_sha256'], 'world mismatch')
    evidence = {s:check_scene(root,s,spec) for s in ('simple','complex')}
    a,b = evidence.values()
    require(a['vision_config']==b['vision_config'] and a['dds_profile']==b['dds_profile'] and
            a['side']==b['side']=='blue' and a['session_id']!=b['session_id'], 'inconsistent runs')
    return dict(simulator_reference=spec['reference_commit'],scenes=evidence,
                official_certification=False, physical_camera_verified=False)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('evidence', nargs='?', type=Path, default=ROOT.parent/'evidence')
    args=ap.parse_args()
    try:
        print(json.dumps(verify(args.evidence),indent=2,ensure_ascii=False))
    except (OSError, ValueError, KeyError, IndexError) as exc:
        ap.exit(1, f'Verification failed: {exc}\n')
