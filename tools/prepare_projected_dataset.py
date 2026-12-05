"""Offline native-state projection labels, independent of image detections.

Use ONLY for training-data annotation. Runtime detectors must never load these
telemetry streams. The output is simulator_projected_approx, not human truth or
pixel-perfect visibility ground truth. Partial occlusion remains uncertain.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from energy_aim import simulation_geometry as sg
from prepare_yolo_dataset import _preflight, _read_json, _preview, SPLITS

BASE_ANGLES = {
    "blue": np.deg2rad([-121.504, -49.504, 22.496, 94.496, 166.496]),
    "red": np.deg2rad([-157.504, -85.504, -13.504, 58.496, 130.496]),
}


def _jsonl(path):
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read annotation stream {path}: {error}") from error
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Stream rows must be JSON objects: {path}")
    return rows


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite telemetry value")
    return number


def _session_data(directory):
    metadata = _read_json(directory/"session.json")
    try:
        camera = metadata["camera"]
        K = np.asarray(camera["K"], float).reshape(3, 3)
        dist = np.asarray(camera.get("dist", []), float)
        width, height = int(camera["width"]), int(camera["height"])
        if (not np.isfinite(K).all() or not np.isfinite(dist).all()
                or K[0, 0] <= 0 or K[1, 1] <= 0
                or not np.allclose(K[2], [0, 0, 1]) or min(width, height) <= 0
                or dist.size not in (0, 4, 5, 8, 12, 14)):
            raise ValueError("Invalid CameraInfo")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Missing/invalid camera metadata in {directory}") from error
    frames = {}
    for row in _jsonl(directory/"frames.jsonl"):
        try:
            name = row["image"]
            if not isinstance(name, str):
                raise ValueError("Invalid image name")
            image = (directory/name).resolve()
            if image.parent != (directory/"images").resolve() or not image.is_file():
                raise ValueError("Frame must refer to a direct images/ file")
            if image in frames:
                raise ValueError("Duplicate frame record")
            frames[image] = _finite(row["sim_stamp_s"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Malformed frame record in {directory}: {error}") from error
    streams = {"rune": [], "launcher": []}
    for row in _jsonl(directory/"telemetry.jsonl"):
        kind = row.get("kind")
        if kind not in streams:
            continue
        try:
            data = dict(row["data"])
            data["stamp"] = _finite(data["stamp"])
            if kind == "rune":
                data["hub_angle"] = _finite(data["hub_angle"])
                data["speed"] = _finite(data["speed"])
                targets = data["targets"]
                if (not isinstance(targets, list) or len(targets) != 5
                        or any(state not in ("off", "pending", "active") for state in targets)):
                    raise ValueError("Invalid actual target light states")
            else:
                data["yaw"] = _finite(data["yaw"])
                data["pitch"] = _finite(data["pitch"])
            previous = streams[kind][-1] if streams[kind] else None
            if previous is not None and data["stamp"] < previous["stamp"]-1e-9:
                raise ValueError("Source clock reset: use a separate capture session")
            if previous is not None and data["stamp"] == previous["stamp"]:
                fields = ("hub_angle", "speed", "targets") if kind == "rune" else ("yaw", "pitch")
                if any(data[field] != previous[field] for field in fields):
                    raise ValueError("Conflicting telemetry at the same source timestamp")
                continue
            streams[kind].append(data)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Malformed {kind} telemetry in {directory}: {error}") from error
    if any(not values for values in streams.values()):
        raise ValueError(f"Both raw rune and launcher telemetry are required: {directory}")
    changes = [(before["stamp"], after["stamp"])
               for before, after in zip(streams["rune"], streams["rune"][1:])
               if before["targets"] != after["targets"]]
    return dict(K=K, dist=dist, size=(width, height), frames=frames,
                streams=streams, times={k: [r["stamp"] for r in v] for k, v in streams.items()},
                light_change_intervals=changes)


def _sample(data, kind, stamp, max_gap):
    rows, times = data["streams"][kind], data["times"][kind]
    index = bisect_left(times, stamp)
    if index < len(times) and abs(times[index]-stamp) <= 1e-8:
        return rows[index], rows[index], 0.
    if index == 0 or index == len(times):
        raise ValueError(f"{kind}_telemetry_not_bracketing_image")
    left, right = rows[index-1], rows[index]
    gap = right["stamp"]-left["stamp"]
    if gap > max_gap+1e-9 or max(stamp-left["stamp"], right["stamp"]-stamp) > max_gap+1e-9:
        raise ValueError(f"{kind}_telemetry_gap_exceeds_limit")
    return left, right, (stamp-left["stamp"])/gap


def _angle(left, right, amount):
    return left + amount*math.atan2(math.sin(right-left), math.cos(right-left))


def _project_plate(center, camera, K, dist, padding=2):
    phases = np.linspace(0., 2*math.pi, 64, endpoint=False)
    circle = np.asarray(center) + .0975*np.c_[np.cos(phases), np.zeros(64), np.sin(phases)]
    pc = (camera["R_world_camera"].T@(circle-camera["camera_world_m"]).T).T
    if np.any(pc[:, 2] <= 1e-6):
        raise ValueError("lit_plate_behind_camera")
    pixels = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K,
                               dist if dist.size else None)[0].reshape(-1, 2)
    if not np.isfinite(pixels).all():
        raise ValueError("nonfinite_plate_projection")
    bounds = [math.floor(pixels[:, 0].min())-padding,
              math.floor(pixels[:, 1].min())-padding,
              math.ceil(pixels[:, 0].max())+padding,
              math.ceil(pixels[:, 1].max())+padding]
    return pixels, bounds


def _color_mask(frame, color):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    if color == "blue":
        return cv2.inRange(hsv, (95, 70, 80), (135, 255, 255))
    return cv2.bitwise_or(cv2.inRange(hsv, (0, 70, 80), (12, 255, 255)),
                         cv2.inRange(hsv, (168, 70, 80), (179, 255, 255)))


def _annotate(frame, stamp, data, color, max_gap, guard, min_color_pixels):
    reasons, boxes = [], []
    try:
        left, right, fraction = _sample(data, "rune", stamp, max_gap)
        g0, g1, g_fraction = _sample(data, "launcher", stamp, max_gap)
    except ValueError as error:
        return [], [str(error)], None
    if (left["targets"] != right["targets"] or any(
            first-guard <= stamp <= last+guard for first, last in data["light_change_intervals"])):
        return [], ["actual_light_state_transition_near_image"], None
    hub = _angle(left["hub_angle"], right["hub_angle"], fraction)
    yaw = _angle(g0["yaw"], g1["yaw"], g_fraction)
    pitch = g0["pitch"]+(g1["pitch"]-g0["pitch"])*g_fraction
    pose = sg.camera_pose(color, yaw, pitch)
    states = left["targets"]
    alignment = dict(image_stamp_s=stamp, rune_source_stamps=[left["stamp"], right["stamp"]],
                     launcher_source_stamps=[g0["stamp"], g1["stamp"]],
                     interpolated_hub_rad=hub, interpolated_yaw_rad=yaw,
                     interpolated_pitch_rad=pitch, actual_target_states=states)
    height, width = frame.shape[:2]
    mask = _color_mask(frame, color)
    side = -1. if color == "blue" else 1.
    for plate_id, state in enumerate(states):
        if state == "off":
            continue
        theta = BASE_ANGLES[color][plate_id]-hub
        center = [.35*math.cos(theta), side*.128, .928+.35*math.sin(theta)]
        try:
            polygon, bounds = _project_plate(center, pose, data["K"], data["dist"])
        except ValueError as error:
            reasons.append(str(error))
            continue
        x0, y0, x1, y1 = bounds
        clipped = x0 < 0 or y0 < 0 or x1 > width or y1 > height
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(width, x1), min(height, y1)
        if x1 <= x0 or y1 <= y0:
            reasons.append("lit_plate_outside_image")
            continue
        if clipped:
            reasons.append("lit_plate_is_cropped")
        roi_polygon = np.rint(polygon-[x0, y0]).astype(np.int32)
        roi = np.zeros((y1-y0, x1-x0), np.uint8)
        cv2.fillPoly(roi, [roi_polygon], 255)
        visible = int(np.count_nonzero((roi > 0) & (mask[y0:y1, x0:x1] > 0)))
        if visible < min_color_pixels:
            reasons.append("lit_plate_has_no_confirmed_visible_team_color")
        boxes.append(dict(class_id=0, class_name="rune_plate", plate_id=plate_id,
                          state_hint=state, pixel_xyxy=[x0, y0, x1, y1],
                          yolo_xywh=[(x0+x1)/(2*width), (y0+y1)/(2*height),
                                     (x1-x0)/width, (y1-y0)/height],
                          projected_center_world_m=center, visible_team_color_pixels=visible,
                          cropped=clipped, label_source="simulator_projected_approx"))
    return boxes, sorted(set(reasons)), alignment


def prepare_projected_dataset(source, output, train_sessions, val_sessions, test_sessions,
                              color=None, max_telemetry_gap_s=.1, light_transition_guard_s=.05,
                              min_visible_color_pixels=8, max_review_previews=64):
    """Project actual lit plate identities offline; never label background crosses.

    Only stable, all-off raw simulator states can create empty accepted labels.
    Any lit plate with missing visibility/alignment/cropping rejects the frame.
    Partial occlusions cannot be established from RGB color presence alone.
    """
    if (not math.isfinite(max_telemetry_gap_s) or max_telemetry_gap_s <= 0
            or not math.isfinite(light_transition_guard_s) or light_transition_guard_s < 0
            or type(min_visible_color_pixels) is not int or min_visible_color_pixels < 1
            or type(max_review_previews) is not int or max_review_previews < 0):
        raise ValueError("Invalid projection/visibility thresholds")
    assignments = dict(train=train_sessions, val=val_sessions, test=test_sessions)
    source, output, sessions, images, unassigned = _preflight(source, output, assignments, color)
    session_data = {s["name"]: _session_data(source/s["name"]) for s in sessions}
    output.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        for prefix in ("images", "labels", "review/images", "review/previews"):
            (output/prefix/split).mkdir(parents=True, exist_ok=True)
    entries, preview_count = [], 0
    summary = {split: dict(projected_images=0, projected_boxes=0, hard_negative_images=0,
                          review_images=0) for split in SPLITS}
    reason_counts = Counter()
    for item in images:
        data = session_data[item["session"]]
        frame = cv2.imread(str(item["source"]))
        if frame is None:
            raise ValueError(f"Source became unreadable after preflight: {item['source']}")
        stamp = data["frames"].get(item["source"].resolve())
        if stamp is None:
            boxes, reasons, alignment = [], ["missing_frame_timestamp"], None
        elif data["size"] != (item["width"], item["height"]):
            boxes, reasons, alignment = [], ["CameraInfo_image_size_mismatch"], None
        else:
            boxes, reasons, alignment = _annotate(frame, stamp, data, item["color"],
                max_telemetry_gap_s, light_transition_guard_s, min_visible_color_pixels)
        if item["cross_split_duplicate"]:
            reasons.append("identical_encoded_frame_in_multiple_splits")
        hard_negative = bool(alignment and all(s == "off" for s in alignment["actual_target_states"]))
        if not boxes and not hard_negative and not reasons:
            reasons.append("cannot_establish_no_visible_lit_plate")
        reasons = sorted(set(reasons))
        review = bool(reasons)
        split, identifier = item["split"], item["image_id"]
        relative_image = Path("review/images" if review else "images")/split/(identifier+item["source"].suffix.lower())
        shutil.copy2(item["source"], output/relative_image)
        label_path = preview_path = None
        if review:
            summary[split]["review_images"] += 1
            reason_counts.update(reasons)
            if preview_count < max_review_previews:
                preview_path = Path("review/previews")/split/(identifier+".jpg")
                _preview(frame, boxes, reasons, output/preview_path)
                preview_count += 1
        else:
            label_path = Path("labels")/split/(identifier+".txt")
            lines = ["0 " + " ".join(f"{v:.8f}" for v in box["yolo_xywh"]) for box in boxes]
            (output/label_path).write_text("\n".join(lines)+( "\n" if lines else ""), encoding="utf-8")
            summary[split]["projected_images"] += 1
            summary[split]["projected_boxes"] += len(boxes)
            summary[split]["hard_negative_images"] += int(hard_negative)
        entries.append(dict(source=str(item["source"]), source_sha256=item["sha256"],
                            session=item["session"], split=split, color=item["color"],
                            width=item["width"], height=item["height"],
                            status="review" if review else "simulator_projected_approx",
                            label_status="simulator_projected_approx", human_ground_truth=False,
                            background_attested=hard_negative, hard_negative=hard_negative,
                            reasons=reasons, output_image=str(relative_image),
                            output_label=None if label_path is None else str(label_path),
                            review_preview=None if preview_path is None else str(preview_path),
                            candidate_boxes=boxes, source_alignment=alignment))
    (output/"dataset.yaml").write_text(
        "# OFFLINE SIMULATOR PROJECTION APPROXIMATION, NOT HUMAN GROUND TRUTH.\n"
        f"path: {json.dumps(str(output), ensure_ascii=False)}\n"
        "train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: rune_plate\n", encoding="utf-8")
    manifest = dict(schema_version=1, source=str(source), output=str(output),
                    label_source="simulator_projected_approx", human_ground_truth=False,
                    manual_review_required=True, training_ready=False,
                    class_names={"0": "rune_plate"},
                    label_definition="Full physical circular plate (.195m diameter) only when actual raw "
                                     "simulator light state is pending or active; off plates and background "
                                     "imitation crosses are not positives.",
                    split_policy="Explicit whole sessions only; no random adjacent-frame split.",
                    telemetry_usage="OFFLINE annotation only. Runtime detectors must not load simulator truth.",
                    limitations=["Projection/interpolation approximation, not human annotations.",
                                 "RGB team-color presence rejects complete lack of visible light, but cannot "
                                 "prove absence of partial occlusion or same-color occluders.",
                                 "World geometry is the pinned simulator geometry; modified target/camera "
                                 "poses or meshes require renewed calibration.",
                                 "Evaluation against these labels must be described as approximate simulator evaluation."],
                    sessions=sessions, unassigned_sessions=unassigned, summary=summary,
                    totals={key: sum(s[key] for s in summary.values()) for key in summary["train"]},
                    review_reason_counts=dict(reason_counts), review_previews_written=preview_count,
                    parameters=dict(max_telemetry_gap_s=max_telemetry_gap_s,
                                    light_transition_guard_s=light_transition_guard_s,
                                    min_visible_color_pixels=min_visible_color_pixels,
                                    circle_samples=64, plate_diameter_m=.195), images=entries)
    (output/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-sessions", nargs="+", required=True)
    parser.add_argument("--val-sessions", nargs="+", required=True)
    parser.add_argument("--test-sessions", nargs="+", required=True)
    parser.add_argument("--color", choices=("blue", "red"))
    parser.add_argument("--max-telemetry-gap-s", type=float, default=.1)
    parser.add_argument("--light-transition-guard-s", type=float, default=.05)
    parser.add_argument("--min-visible-color-pixels", type=int, default=8)
    parser.add_argument("--max-review-previews", type=int, default=64)
    args = parser.parse_args()
    try:
        result = prepare_projected_dataset(args.source, args.output, args.train_sessions,
            args.val_sessions, args.test_sessions, args.color, args.max_telemetry_gap_s,
            args.light_transition_guard_s, args.min_visible_color_pixels, args.max_review_previews)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(2, f"Cannot prepare projected dataset: {error}\n")
    print(json.dumps(dict(output=result["output"], label_source=result["label_source"],
                          totals=result["totals"], human_ground_truth=False), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
