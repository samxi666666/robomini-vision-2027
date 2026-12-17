"""Verify paired rows, seed partitions and independently reconstruct totals."""

from collections import Counter
from pathlib import Path
import argparse
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("simple", "clutter", "dim", "harsh", "extreme")
FIELDS = "tp fp fn partial pending_tp activated_tp pending_fp activated_fp".split()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def verify(folder, model_hash):
    report = json.loads((folder / "results.json").read_text())
    require(report["model_sha256"] == model_hash, "Wrong weights")
    start = report["seed_start"]
    n = report["positive_per_group"]
    require(
        n == 48 and report["negative_per_group"] == 12,
        "Expected 48 positive and 12 negative images per condition",
    )
    rows = {}
    with (folder / "frames.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["condition"], int(row["seed"]), row["variant"])
            require(key not in rows, "Duplicate " + str(key))
            rows[key] = row
    result = {}
    for condition in CONDITIONS:
        for ver, kind in [("v0.5.0", "previous"), ("v0.6.0", "current")]:
            totals = Counter()
            for seed in range(start, start + n + 12):
                row = rows.pop((condition, seed, ver))
                c = {k: int(row[k]) for k in FIELDS}
                require(min(c.values()) >= 0, "Negative count")
                expected = 3 if seed < start + n else 0
                require(
                    c["tp"] + c["fn"] == expected == int(row["references"]),
                    "Reference count mismatch",
                )
                require(
                    c["tp"] == c["pending_tp"] + c["activated_tp"]
                    and c["fp"] == c["pending_fp"] + c["activated_fp"],
                    "Class breakdown mismatch",
                )
                require(
                    c["pending_tp"] <= 1 and c["activated_tp"] <= 2,
                    "Non-unique matches",
                )
                totals.update(c)
                if not expected:
                    totals["negative_fp"] += c["fp"]
            totals["precision"] = totals["tp"] / max(1, totals["tp"] + totals["fp"])
            totals["recall"] = totals["tp"] / max(1, totals["tp"] + totals["fn"])
            require(
                dict(totals) == report["conditions"][condition][kind],
                "Bad summary in " + condition,
            )
            result.setdefault(kind, Counter()).update(
                {k: totals[k] for k in ("tp", "fp", "fn")}
            )
    require(not rows, "Unexpected extra measurements")
    return set(range(start, start + n + 12)), result


def check(folder):
    digest = hashlib.sha256(
        (ROOT / "models/rune_plate_harsh_v1.onnx").read_bytes()
    ).hexdigest()
    seeds, a = verify(folder / "regression", digest)
    extra, b = verify(folder / "holdout", digest)
    require(seeds.isdisjoint(extra), "Seed sets overlap")
    return dict(regression=a, holdout=b, images=600, paired=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checks", type=Path, default=ROOT.parent / "checks", nargs="?")
    print(json.dumps(check(parser.parse_args().checks), indent=2))
