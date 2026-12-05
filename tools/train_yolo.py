"""Train a provisional rune_plate locator from an explicitly supplied local dataset.

Simulator-projected and CV-assisted labels are not human ground truth. Keep
whole-session splits; the separate test split must not select checkpoints.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True, type=Path)
    ap.add_argument('--model', required=True, type=Path, help='existing local pretrained YOLO .pt file')
    ap.add_argument('--output', required=True, type=Path, help='new run directory')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--epochs', type=int, default=35)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    data, model, out = args.data.resolve(), args.model.resolve(), args.output.resolve()
    if not data.is_file() or not model.is_file():
        ap.error('Both dataset YAML and pretrained weights must exist locally')
    if out.exists() and any(out.iterdir()):
        ap.error('Refusing to reuse a nonempty training run directory')
    if min(args.epochs, args.imgsz, args.batch) <= 0:
        ap.error('epochs, imgsz, and batch must be positive')
    import torch
    import ultralytics
    from ultralytics import YOLO
    torch.set_num_threads(4)
    provenance = dict(dataset_yaml=str(data), dataset_yaml_sha256=sha256(data),
                      pretrained_model=str(model), pretrained_sha256=sha256(model),
                      ultralytics=ultralytics.__version__, torch=torch.__version__,
                      device=args.device, seed=args.seed, status='training',
                      label_caution='Simulator-derived labels require visual review; not human ground truth.',
                      assessment_evidence=False, test_used_for_checkpoint_selection=False)
    manifest = data.parent/'manifest.json'
    if manifest.is_file():
        provenance['dataset_manifest_sha256'] = sha256(manifest)
    started = time.monotonic()
    net = YOLO(str(model))
    net.train(data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
              device=args.device, workers=0, cache=False, amp=False,
              project=str(out.parent), name=out.name, exist_ok=False,
              seed=args.seed, patience=10, close_mosaic=5,
              degrees=12, translate=.10, scale=.25, fliplr=0., flipud=0.,
              hsv_h=.015, hsv_s=.30, hsv_v=.35, mosaic=.5, mixup=0., plots=True)
    best = out/'weights/best.pt'
    if not best.is_file():
        raise RuntimeError('Training did not produce best.pt')
    provenance.update(status='complete_provisional_model', wall_s=time.monotonic()-started,
                      best_weights=str(best), best_sha256=sha256(best),
                      classes=YOLO(str(best)).names)
    (out/'training_provenance.json').write_text(json.dumps(provenance, indent=2, ensure_ascii=False))
    print(json.dumps(provenance, ensure_ascii=False))


if __name__ == '__main__':
    main()
