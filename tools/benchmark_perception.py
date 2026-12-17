"""Paired offline v0.5 / v0.6 comparison, sharing YOLO only for identical input."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import csv
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.compare_lights import (
    OnnxProposals,
    WEIGHTS,
    HybridDetector,
    sample,
    evaluate,
)


def run(folder, seed, count):
    cv2.setNumThreads(1)
    folder.mkdir(parents=True, exist_ok=False)
    provider = OnnxProposals(WEIGHTS)
    report = dict(
        seed_start=seed,
        positive_per_group=count,
        negative_per_group=(count + 3) // 4,
        model_sha256=sha256(WEIGHTS.read_bytes()).hexdigest(),
        opencv=cv2.__version__,
        numpy=np.__version__,
        conditions={},
    )
    rows = []
    for condition in ("simple", "clutter", "dim", "harsh", "extreme"):
        totals = [Counter(), Counter()]
        saved = set()
        negatives = [0, 0]
        for k in range(count + (count + 3) // 4):
            frame, refs = sample(seed + k, condition, k >= count)
            original = provider(frame)

            def proposals(view):
                return original if view is frame else provider(view)

            outputs = []
            for i in (0, 1):
                model = HybridDetector(
                    proposal_provider=proposals, sector_check=bool(i)
                )
                detections = model.detect(frame)
                m = evaluate(detections, refs)
                totals[i].update(m)
                if not refs:
                    negatives[i] += m["fp"]
                outputs.append((m, model, detections))
                rows.append(
                    dict(
                        condition=condition,
                        seed=seed + k,
                        variant=["v0.5.0", "v0.6.0"][i],
                        references=len(refs),
                        view=model.view_mode,
                        boxes=len(model.last_rois),
                        sector_candidates=model.sector_count,
                        vetoed_pairs=model.pair_vetoes,
                        **m,
                    )
                )
            a, b = [v[0] for v in outputs]
            tags = []
            if k == 0:
                tags.append("first")
            if b["tp"] > a["tp"] and not b["fp"]:
                tags.append("gain")
            if b["tp"] < a["tp"] or b["fp"] > a["fp"]:
                tags.append("loss")
            if b["fn"] and refs:
                tags.append("miss")
            for tag in tags:
                if tag in saved:
                    continue
                saved.add(tag)
                for i, (_, model, dets) in enumerate(outputs):
                    path = folder / f"{condition}_{tag}_{seed + k}_{i}.jpg"
                    ok, buf = cv2.imencode(".jpg", model.annotate(frame, dets))
                    if not ok:
                        raise IOError(str(path))
                    path.write_bytes(buf.tobytes())
        for i, t in enumerate(totals):
            t["negative_fp"] = negatives[i]
            t["precision"] = t["tp"] / max(1, t["tp"] + t["fp"])
            t["recall"] = t["tp"] / max(1, t["tp"] + t["fn"])
        report["conditions"][condition] = dict(previous=totals[0], current=totals[1])
        print(condition, [(t["tp"], t["fp"], t["fn"]) for t in totals], flush=True)
    with (folder / "frames.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder / "results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=202712)
    parser.add_argument("--count", type=int, default=48)
    args = parser.parse_args()
    if args.seed < 0 or args.count < 1:
        parser.error("Bad seed or count")
    run(args.output, args.seed, args.count)
