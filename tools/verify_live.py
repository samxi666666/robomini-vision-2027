"""Validate the delivered camera-only clip against its capture metadata and CSV."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import cv2


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root):
    folder = root / "checks" / "live"
    meta = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    video = root / "03_DCXW100_实时相机.mp4"
    log = folder / "frames.csv"
    require(meta["source"] == "live_camera" and meta["detection_enabled"] is False,
            "Expected a camera-only recording")
    require(digest(video) == meta["video_sha256"] and digest(log) == meta["csv_sha256"],
            "Recording or log hash mismatch")
    require((meta["width"], meta["height"]) == (1280, 720), "Expected 720p")
    with log.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == meta["observations"] and len(rows) >= 2, "Wrong observation count")
    previous, last_slot = -1.0, -1
    for i, row in enumerate(rows):
        t = float(row["elapsed_s"])
        slot = int(row["video_index"])
        require(int(row["observation"]) == i and t > previous and t >= 0,
                f"Invalid observation time or number at row {i}")
        require(all(row[k] == "" for k in ("pending", "activated", "partial_pending")),
                "Unexpected detection values in camera-only mode")
        # The clock in frames.csv is rounded to 5 decimal places.
        require(slot > last_slot and abs(t * meta["encoded_fps"] - slot) <= 0.5002,
                f"Wrong encoded frame index at row {i}")
        previous, last_slot = t, slot
    require(int(rows[0]["video_index"]) == 0, "Recording must start at index 0")
    try:
        location = os.path.relpath(video)
    except ValueError:
        location = str(video)
    cap = cv2.VideoCapture(location)
    frames = 0
    try:
        require(cap.isOpened(), "Could not open video")
        rate = cap.get(cv2.CAP_PROP_FPS)
        require(rate > 0 and abs(rate - meta["encoded_fps"]) < 0.01, "Encoding rate differs")
        while True:
            ok, image = cap.read()
            if not ok:
                break
            require(image.shape[:2] == (720, 1280), "Unexpected frame dimensions")
            frames += 1
    finally:
        cap.release()
    require(frames == meta["encoded_frames"] == last_slot + 1, "Frame count differs")
    require(abs(frames / rate - meta["seconds"]) < 0.001, "Duration differs")
    return {
        "source_metadata": meta["source"],
        "capture_started": meta["start_local"],
        "camera_index": meta["camera_index"],
        "backend": meta["backend"],
        "size": [1280, 720],
        "observations": len(rows),
        "observations_per_second": round((len(rows)-1) / (previous-float(rows[0]["elapsed_s"])), 3),
        "encoded_frames": frames,
        "encoded_fps": round(rate, 3),
        "duration_seconds": round(frames / rate, 3),
        "detection_enabled": False,
        "video_and_csv_hashes_match": True,
        "timestamps_and_frame_indices_match": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[2])
    print(json.dumps(verify(parser.parse_args().root), indent=2))
