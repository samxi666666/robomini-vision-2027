"""Camera/video detection, calibrated pose and angle display. Outputs are advisory."""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .detector_factory import add_detector_arguments, detector_from_arguments
from .geometry import estimate_pose, aim_angles


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', default='0', help='camera index, or video filename')
    ap.add_argument('--color', choices=['red', 'blue'], default='blue')
    ap.add_argument('--config', help='measured calibration JSON; demo JSON is video-only')
    ap.add_argument('--yaw', type=float, default=0, help='current yaw feedback in degrees, left positive')
    ap.add_argument('--pitch', type=float, default=0, help='current pitch feedback in degrees, up positive')
    ap.add_argument('--log', help='CSV output file')
    ap.add_argument('--output', help='annotated mp4 output file')
    ap.add_argument('--headless', action='store_true')
    add_detector_arguments(ap)
    args = ap.parse_args()
    source = int(args.source) if args.source.isdecimal() else args.source
    cfg = json.loads(Path(args.config).read_text()) if args.config else None
    if cfg and cfg.get('demonstration_only') and isinstance(source, int):
        ap.error('Demo calibration cannot be used with a real camera. Measure K, distortion and geometry.')
    if cfg:
        missing = [k for k in ['K','dist','image_size','R_base_camera','t_base_camera_m'] if k not in cfg]
        if missing:
            ap.error('Incomplete calibration, missing: '+', '.join(missing))
    try:
        detector = detector_from_arguments(args)
    except (ValueError, RuntimeError, FileNotFoundError, ImportError) as exc:
        ap.error(str(exc))
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f'Cannot open {source!r}. Check camera permission/index or video path.')
    writer = None
    log_file = open(args.log, 'w', newline='') if args.log else None
    log = csv.DictWriter(log_file, fieldnames=['frame','time_s','pending_count','activated_count',
                                             'pose_valid','reprojection_px','x_m','y_m','z_m',
                                             'yaw_deg','pitch_deg','delta_yaw_deg','delta_pitch_deg']) if log_file else None
    if log:
        log.writeheader()
    index = 0
    start = time.monotonic()
    file_fps = cap.get(cv2.CAP_PROP_FPS)
    file_fps = file_fps if 0 < file_fps < 500 else 30
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            stamp = time.monotonic() - start if isinstance(source, int) else index/file_fps
            try:
                detections = detector.detect(frame)
            except (ImportError, RuntimeError, OSError, ValueError) as exc:
                raise SystemExit(f'{args.detector} detection failed: {exc}') from exc
            view = detector.annotate(frame, detections)
            pending_all = [d for d in detections if d.state == 'pending']
            pending = pending_all if len(pending_all)==1 and pending_all[0].confidence>=0.8 else []
            row = dict(frame=index, time_s=stamp, pending_count=len(pending),
                       activated_count=sum(d.state == 'activated' for d in detections), pose_valid=False)
            status = 'DETECTION ONLY - calibration required'
            if cfg:
                if list(cfg['image_size']) != [frame.shape[1], frame.shape[0]]:
                    raise ValueError('Image resolution differs from calibration. Recalibrate or use matching capture size.')
                if len(pending) == 1:
                    pose = estimate_pose(pending[0].light_centers, np.array(cfg['K']), np.array(cfg['dist']),
                                         cfg.get('arm_radius_m'),
                                         object_points_m=cfg.get('object_points_m'))
                    if pose is not None:
                        angles = aim_angles(pose.tvec, np.array(cfg['R_base_camera']),
                                            np.array(cfg['t_base_camera_m']), args.yaw, args.pitch)
                        row.update(pose_valid=True, reprojection_px=pose.reprojection_error,
                                   x_m=float(pose.tvec[0]), y_m=float(pose.tvec[1]), z_m=float(pose.tvec[2]),
                                   **{k:angles[k] for k in ['yaw_deg','pitch_deg','delta_yaw_deg','delta_pitch_deg']})
                        status = f"dyaw {angles['delta_yaw_deg']:+.2f}  dpitch {angles['delta_pitch_deg']:+.2f} deg"
                    else:
                        status = 'POSE REJECTED'
                else:
                    status = 'NO UNIQUE PENDING TARGET'
            cv2.putText(view, status, (18, 28), cv2.FONT_HERSHEY_SIMPLEX, .6, (255,255,255), 2)
            cv2.putText(view, 'ADVISORY ONLY - entered yaw/pitch feedback; no firing output', (18, 54),
                        cv2.FONT_HERSHEY_SIMPLEX, .44, (180,220,255), 1)
            if cfg and cfg.get('demonstration_only'):
                cv2.putText(view, 'SYNTHETIC DEMO - NOT OFFICIAL SIMULATION', (18, view.shape[0]-18),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (0,200,255), 2)
            if log:
                log.writerow(row)
            if args.output:
                if writer is None:
                    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*'mp4v'), file_fps,
                                             (view.shape[1], view.shape[0]))
                    if not writer.isOpened():
                        raise RuntimeError('VideoWriter failed; choose an mp4 path with writable parent.')
                writer.write(view)
            if not args.headless:
                cv2.imshow('Energy target - q to quit', view)
                if cv2.waitKey(1 if isinstance(source, int) else max(1, round(1000/file_fps))) & 255 == ord('q'):
                    break
            index += 1
    finally:
        cap.release()
        if writer:
            writer.release()
        if log_file:
            log_file.close()
        if not args.headless:
            cv2.destroyAllWindows()
    print(json.dumps({'frames':index,'input':args.source,'detector_backend':args.detector,
                      'camera_measured':isinstance(source,int),
                      'official_simulation_tested':False}, ensure_ascii=False))


if __name__ == '__main__':
    main()
