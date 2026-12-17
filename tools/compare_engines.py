"""Compare ROI and per-state counts, without assuming box coordinates are identical."""
import argparse
import csv
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from energy_aim.camera_profile import PortableProposals
from energy_aim.onnx_detector import OnnxProposals
from energy_aim.hybrid_detector import HybridDetector


def counts(detector, image):
    detections = detector.detect(image)
    return [len(detector.last_rois)] + [
        sum(d.state == kind for d in detections)
        for kind in ('pending', 'activated', 'partial_pending')
    ]


def compare(base, camera, output):
    cv2.setNumThreads(3)
    model = ROOT / 'models/rune_plate_harsh_v1.onnx'
    engines = [HybridDetector('blue', proposal_provider=backend(model))
               for backend in (OnnxProposals, PortableProposals)]
    records = []
    for name in ('simple', 'complex', 'camera'):
        folder = camera if name == 'camera' and camera else base / name
        files = sorted(folder.glob('view_*.png' if name == 'camera' else '*.png'))
        if not files:
            raise ValueError('Missing images in ' + str(folder))
        for file in files:
            image = cv2.imdecode(np.frombuffer(file.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (720, 1280):
                raise ValueError(str(file))
            a, b = (counts(detector, image) for detector in engines)
            records.append([name, file.name, *a, *b, a == b])
    with output.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        cols = [k+'_'+j for k in ('ort','dnn') for j in ('roi','pending','activated','partial')]
        writer.writerow(['series','image',*cols,'match_counts'])
        writer.writerows(records)
    print(sum(row[-1] for row in records), 'matching counts out of', len(records))
    return all(row[-1] for row in records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--camera', type=Path, help='Optional full calibration image directory')
    args = parser.parse_args()
    sys.exit(0 if compare(args.evidence, args.camera, args.output) else 1)
