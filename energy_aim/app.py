"""Display USB camera or video lamp states. No ROS, pose or hardware output."""
import argparse
import csv
import json
from pathlib import Path
import time
import sys

import cv2

from .camera_profile import CameraProfile, portable_detector
from .detector_factory import add_detector_arguments, detector_from_arguments


PROFILE = Path(__file__).resolve().parents[1]/'config/dcxw100.json'


def source_type(source):
    if source.isdecimal():
        return int(source), True
    return source, source.startswith('/dev/video')


def configure_camera(capture, size):
    width, height = size
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def verify_size(frame, expected):
    actual = (frame.shape[1], frame.shape[0])
    if expected is not None and actual != tuple(expected):
        raise ValueError(f'Requested {expected[0]}x{expected[1]}, received {actual[0]}x{actual[1]}. '
                         'Check device mode or use --allow-native-size for display only.')
    return actual


def open_source(source, live, size, flexible):
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if live and sys.platform=='win32' else [cv2.CAP_ANY]
    errors = []
    for backend in backends:
        cap = cv2.VideoCapture(source, backend)
        try:
            if not cap.isOpened():
                raise RuntimeError('cannot open')
            if live:
                configure_camera(cap,size)
            for _ in range(8 if live else 1):
                ok, first = cap.read()
                if ok and first is not None:
                    verify_size(first,size if live and not flexible else None)
                    return cap, first
            raise RuntimeError('empty input')
        except (RuntimeError, ValueError, cv2.error) as exc:
            errors.append(str(exc))
            cap.release()
    raise RuntimeError(f'Input {source!r}: '+', '.join(errors))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', default='0', help='camera index or video filename')
    ap.add_argument('--color', choices=['red', 'blue'], default='blue')
    ap.add_argument('--profile', type=Path, default=PROFILE)
    ap.add_argument('--allow-native-size', action='store_true')
    ap.add_argument('--log', type=Path, help='CSV observations')
    ap.add_argument('--output', type=Path, help='annotated MP4')
    ap.add_argument('--headless', action='store_true')
    ap.add_argument('--frames', type=int, help='process at most N frames')
    ap.add_argument('--engine', choices=['default','opencv'], default='default',
                    help='opencv uses the bundled ONNX via OpenCV DNN on CPU')
    ap.add_argument('--undistort', action='store_true', help='Explicitly remap the calibrated 720p stream once')
    ap.add_argument('--camera-video', action='store_true', help='Input is a recording from the calibrated camera')
    add_detector_arguments(ap)
    ap.set_defaults(detector='yolo-roi')
    args = ap.parse_args()
    if args.detector == 'yolo-roi' and not args.yolo_weights:
        args.yolo_weights = str(PROFILE.parents[1]/'models/rune_plate_harsh_v1.onnx')
    source, live = source_type(args.source)
    if args.undistort and not (live or args.camera_video):
        ap.error('For a file, use --camera-video only with recordings from the same camera')
    if args.undistort and args.allow_native_size:
        ap.error('Cannot apply a fixed calibration at a different resolution')
    dests = [p.resolve() for p in (args.log, args.output) if p]
    if len(set(dests)) != len(dests) or Path(args.source).resolve() in dests:
        ap.error('Use separate paths for source, log and output.')
    if args.frames is not None and args.frames <= 0:
        ap.error('--frames must be positive')
    if any(p.exists() for p in dests):
        ap.error('Output already exists. Choose a new filename.')
    if args.output and args.output.suffix.lower() != '.mp4':
        ap.error('--output requires .mp4')
    try:
        profile = json.loads(args.profile.read_text(encoding='utf-8'))
        geometry = CameraProfile(profile)
        size = geometry.size
        detector = portable_detector(args) if args.engine=='opencv' else detector_from_arguments(args)
    except (KeyError, ValueError, OSError, RuntimeError, ImportError) as exc:
        ap.error(str(exc))
    for path in dests:
        path.parent.mkdir(parents=True, exist_ok=True)
    cap, first = open_source(source, live, size, args.allow_native_size)
    writer = log_file = None
    index = 0
    last_slot = -1
    first_time = None
    expected = size if live and not args.allow_native_size else None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if 0 < fps < 500 else 30.
        if live:
            fps = min(fps,30.)
        last_view = None
        started = time.monotonic()
        while args.frames is None or index < args.frames:
            tick = time.monotonic()
            ok, frame = (True, first) if index==0 else cap.read()
            if not ok or frame is None:
                if index == 0 or live:
                    raise RuntimeError(f'No camera/video frame available at index {index}.')
                break
            actual = verify_size(frame, expected)
            expected = actual
            matched = (live or args.camera_video) and actual==size
            if args.camera_video and not matched:
                raise ValueError('Recording does not match the calibrated resolution')
            if args.undistort:
                frame = geometry.correct(frame)
            stamp = time.monotonic() - started if live else index/fps
            detections = detector.detect(frame)
            view = detector.annotate(frame, detections)
            counts = {key: sum(d.state == key for d in detections)
                      for key in ('pending', 'activated', 'partial_pending')}
            row = dict(frame=index, time_s=round(stamp, 6), width=actual[0], height=actual[1],
                       **counts, roi_count=len(getattr(detector, 'last_rois', [])),
                       recovered_rois=getattr(detector, 'recovered_count', 0))
            row.update(proposal_view=getattr(detector,'view_mode','raw'),
                       sector_candidates=getattr(detector,'sector_count',0),
                       vetoed_pairs=getattr(detector,'pair_vetoes',0))
            row.update(input_kind='camera' if live else 'replay', profile_match=int(matched),
                       remapped=int(args.undistort), engine=args.engine,
                       elapsed_ms=round(1000*(time.monotonic()-tick),2))
            rate = (index+1)/max(1e-6, time.monotonic()-started)
            title = f"{'LIVE' if live else 'REPLAY'}   {actual[0]}x{actual[1]}   " \
                    f"{args.detector}   {rate:.1f} fps   ROI {row['roi_count']}"
            label = 'CORRECTED' if args.undistort else ('RAW K' if matched else 'RAW')
            title += f"   {label}   t={stamp:.2f}s"
            info = f"PENDING {row['pending']}    ACTIVE {row['activated']}    " \
                   f"PARTIAL {row['partial_pending']}    VIEW {row['proposal_view']}    SECTOR {row['sector_candidates']}"
            for y, text in ((24, title),(49, info)):
                cv2.putText(view,text,(12,y),0,.55,(18,22,22),3,cv2.LINE_AA)
                cv2.putText(view,text,(12,y),0,.55,(248,250,245),1,cv2.LINE_AA)
            if args.output:
                if writer is None:
                    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'mp4v'), fps, actual)
                    if not writer.isOpened():
                        raise RuntimeError('VideoWriter failed. Check available codecs and output path.')
                if first_time is None:
                    first_time = stamp
                # Live MP4 has a constant clock. Hold the last image until the next
                # real sample. Do not invent CSV rows for the held frames.
                slot = round((stamp-first_time)*fps) if live else index
                previous = last_slot
                if slot>last_slot:
                    for _ in range(last_slot+1, slot):
                        writer.write(last_view)
                    writer.write(view)
                    last_slot = slot
                    last_view = view.copy()
                row.update(video_index=slot if slot>previous else -1,
                           encoded_fps=fps)
            if args.log:
                if log_file is None:
                    log_file = args.log.open('x', newline='', encoding='utf-8')
                    log = csv.DictWriter(log_file, fieldnames=list(row))
                    log.writeheader()
                log.writerow(row)
            index += 1
            if not args.headless:
                cv2.imshow('ROBOMINI | Lamp states', view)
                wait_ms = 1 if live else max(1, round(1000*(1/fps-(time.monotonic()-tick))))
                if (cv2.waitKey(wait_ms) & 255 in (ord('q'),ord('Q'),27)
                    or cv2.getWindowProperty('ROBOMINI | Lamp states',cv2.WND_PROP_VISIBLE)==0):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if log_file is not None:
            log_file.close()
        if not args.headless:
            cv2.destroyAllWindows()
    print(json.dumps(dict(frames=index, input=args.source, image_size=actual, camera_input=live,
                          detector_backend=args.detector, calibrated=matched, remapped=args.undistort, engine=args.engine), ensure_ascii=False))


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        raise SystemExit(str(exc)) from exc
