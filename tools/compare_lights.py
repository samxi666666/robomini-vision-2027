"""Run frozen ONNX proposals once per synthetic sample and compare two ROI passes."""
import argparse
import json
import sys
from pathlib import Path
from collections import Counter
from hashlib import sha256

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from energy_aim.hybrid_detector import HybridDetector
from energy_aim.onnx_detector import OnnxProposals
from tools.augment_harsh_dataset import augment_image

WEIGHTS = ROOT / 'models/rune_plate_harsh_v1.onnx'


def plate(frame, center, radius, angle, lights):
    cv2.circle(frame, tuple(center), int(radius), (35, 37, 36), -1, cv2.LINE_AA)
    for j in range(4):
        a = angle + j*np.pi/2
        point = np.array(center) + radius*.49*np.array([np.cos(a), np.sin(a)])
        polygon = cv2.boxPoints((tuple(point), (.42*radius, .205*radius), np.degrees(a)))
        color = (255, 155, 0) if j in lights else (20, 21, 20)
        cv2.fillConvexPoly(frame, np.rint(polygon).astype(np.int32), color, lineType=cv2.LINE_AA)


def sample(seed, condition, negative=False):
    rng = np.random.default_rng(seed)
    frame = np.full((720, 1280, 3), (211, 203, 193), np.uint8)
    if condition != 'simple':
        for _ in range(60):
            x, y = rng.integers([0, 0], [1280, 720])
            dx, dy = rng.integers([-140, -90], [140, 90])
            color = [(60, 62, 61), (247, 251, 255), (255, 155, 0), (84, 140, 255)][rng.integers(4)]
            cv2.line(frame, (x, y), (x+dx, y+dy), color, int(rng.integers(5, 22)))
        for x in (125, 1120):
            plate(frame, (x, int(rng.integers(95, 630))), 55, rng.random()*3, [0, 1])
    hub = rng.integers([526, 286], [765, 426])
    roll, radius = rng.random()*np.pi*2, rng.uniform(162., 225.)
    angles = roll + np.arange(5)*(2*np.pi/5)
    centers = np.rint(hub + radius*np.stack([np.cos(angles), np.sin(angles)], axis=1)).astype(int)
    refs, boxes = [], []
    for c in centers:
        cv2.line(frame, tuple(hub), tuple(c), (136, 132, 128), 15)
    cv2.circle(frame, tuple(hub), 48, (56, 58, 55), -1)
    for i, (a, c) in enumerate(zip(angles, centers)):
        r = int(radius*.28)
        lights = [] if negative or i>2 else ([0, 1, 2, 3] if i==0 else [0, 2])
        plate(frame, c, r, a, lights)
        if lights:
            refs.append((c, r, 'pending' if i==0 else 'activated'))
            boxes.append([*(c-r), *(c+r)])
    if condition == 'dim':
        frame = cv2.convertScaleAbs(frame, alpha=.34, beta=5)
    if condition in ('harsh', 'extreme'):
        frame, _ = augment_image(frame, boxes, seed+24000, condition)
    return frame, refs


def evaluate(dets, refs):
    # An uncertain three-lamp reading is NOT counted as a correct full state.
    remaining = list(refs)
    counts = Counter(tp=0, fp=0, partial=0, pending_tp=0, activated_tp=0, pending_fp=0, activated_fp=0)
    for d in dets:
        if d.state == 'partial_pending':
            counts['partial'] += 1
            continue
        for j, (c, r, state) in enumerate(remaining):
            if d.state == state and np.linalg.norm(c-d.center) <= .40*r:
                counts['tp'] += 1
                counts[d.state+'_tp'] += 1
                remaining.pop(j)
                break
        else:
            counts['fp'] += 1
            counts[d.state+'_fp'] += 1
    counts['fn'] = len(remaining)
    return counts


def run(start, count, folder):
    cv2.setNumThreads(1)
    provider = OnnxProposals(WEIGHTS)
    report = dict(kind='synthetic_lamp_state_regression', seed_start=start, seeds_per_group=count,
                  negatives_per_group=(count+3)//4, model_sha256=sha256(WEIGHTS.read_bytes()).hexdigest(),
                  versions=dict(opencv=cv2.__version__, numpy=np.__version__), conditions={})
    folder.mkdir(exist_ok=True, parents=True)
    for condition in ('simple','clutter','dim','harsh','extreme'):
        scores = [Counter(), Counter()]
        for k in range(count+(count+3)//4):
            frame, refs = sample(start+k, condition, k>=count)
            boxes = provider(frame)
            for i, adaptive in enumerate((False, True)):
                det = HybridDetector(proposal_provider=lambda _: boxes, adaptive_roi=adaptive, sector_check=False)
                found = det.detect(frame)
                scores[i].update(evaluate(found, refs))
                if k == 0:
                    cv2.imwrite(str(folder / f'{condition}_{i}.jpg'), det.annotate(frame, found))
        for s in scores:
            s['recall'] = round(s['tp']/max(1, s['tp']+s['fn']), 5)
            s['precision'] = round(s['tp']/max(1, s['tp']+s['fp']), 5)
        report['conditions'][condition] = dict(original=scores[0], adaptive=scores[1])
        print(condition, scores, flush=True)
    (folder/'comparison.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'runs'/'comparison')
    parser.add_argument('--count', type=int, default=48)
    parser.add_argument('--seed', type=int, default=202712)
    args = parser.parse_args()
    if args.count < 1 or args.seed < 0:
        parser.error('Require a positive count and a nonnegative seed.')
    run(args.seed, args.count, args.output)
