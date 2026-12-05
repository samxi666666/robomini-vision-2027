"""Build explicitly separated session splits with UNREVIEWED pseudo labels.

The existing HSV/geometric detector is only an annotation assistant. Empty,
ambiguous, blurred, or clipped observations go to review, never silently to the
negative training set. The generated boxes are not human ground truth.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from energy_aim.detector import Detector

SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
# Source-derived nominal geometry, not a manually measured image annotation.
PLATE_RADIUS_M = .195 / 2
LIGHT_CENTER_RADIUS_M = .0475


def _read_json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Invalid session metadata: {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Session metadata must be a JSON object: {path}")
    return value


def _preflight(source, output, assignments, color):
    source, output = Path(source).expanduser().resolve(), Path(output).expanduser().resolve()
    if not source.is_dir():
        raise ValueError(f"Source directory does not exist: {source}")
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("Source and output directories must be separate, without nesting")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Refusing to overwrite nonempty output: {output}")
    if color is not None and color not in ("blue", "red"):
        raise ValueError("color must be blue or red")
    seen = set()
    sessions = []
    images = []
    for split in SPLITS:
        names = list(assignments[split])
        if not names:
            raise ValueError(f"Explicit {split} session selection must not be empty")
        for name in names:
            if (not isinstance(name, str) or not name or name in (".", "..")
                    or "/" in name or "\\" in name):
                raise ValueError(f"Session must be a direct directory name: {name!r}")
            if name in seen:
                raise ValueError(f"Session selected more than once/across splits: {name}")
            seen.add(name)
            directory = source / name
            if directory.is_symlink() or not directory.is_dir():
                raise ValueError(f"Missing or symlinked session: {directory}")
            metadata_path = directory / "session.json"
            metadata = _read_json(metadata_path) if metadata_path.exists() else {}
            session_color = metadata.get("color", color)
            if session_color not in ("blue", "red"):
                raise ValueError(f"Set session.json color or --color for {name}")
            background = metadata.get("verified_background", False)
            if type(background) is not bool:
                raise ValueError(f"verified_background must be a JSON boolean: {name}")
            image_directory = directory / "images"
            if image_directory.is_symlink() or not image_directory.is_dir():
                raise ValueError(f"Missing or symlinked images directory: {image_directory}")
            files = sorted(p for p in image_directory.iterdir()
                           if p.suffix.lower() in IMAGE_SUFFIXES)
            if not files:
                raise ValueError(f"No JPG/JPEG/PNG images: {image_directory}")
            sessions.append(dict(name=name, split=split, color=session_color,
                                 verified_background=background, image_count=len(files)))
            for index, path in enumerate(files):
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"Image is not a regular source file: {path}")
                frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if frame is None or min(frame.shape[:2]) < 8:
                    raise ValueError(f"Unreadable or too-small image: {path}")
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                images.append(dict(source=path, session=name, split=split,
                                   color=session_color, verified_background=background,
                                   image_id=f"{name}__{index:06d}", sha256=digest,
                                   width=frame.shape[1], height=frame.shape[0]))
    # Repeated encoded frames in different splits are held out for review too.
    hash_splits = {}
    for item in images:
        hash_splits.setdefault(item["sha256"], set()).add(item["split"])
    for item in images:
        item["cross_split_duplicate"] = len(hash_splits[item["sha256"]]) > 1
    unassigned = sorted(p.name for p in source.iterdir()
                        if p.is_dir() and (p / "images").is_dir() and p.name not in seen)
    return source, output, sessions, images, unassigned


def _component_id(labels, point):
    height, width = labels.shape
    x, y = np.rint(point).astype(int)
    if not (0 <= x < width and 0 <= y < height):
        return None
    if labels[y, x]:
        return int(labels[y, x])
    # A JPEG hole at the rectangle center may shift the nearest colored pixel.
    nearby = labels[max(0, y-2):min(height, y+3), max(0, x-2):min(width, x+3)]
    ids = set(int(v) for v in np.unique(nearby) if v)
    return next(iter(ids)) if len(ids) == 1 else None


def _boxes(frame, detector, min_confidence, min_focus, padding):
    detections = detector.detect(frame)
    mask = detector.last_mask
    if mask is None or mask.shape != frame.shape[:2]:
        return [], detections, ["missing_color_mask"], None
    _, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    height, width = frame.shape[:2]
    boxes, reasons, all_components = [], [], set()
    if sum(d.state == "pending" for d in detections) > 1:
        reasons.append("multiple_pending_candidates")
    if len(detections) > 5:
        reasons.append("more_than_five_plate_candidates")
    focus_values = []
    for detection in detections:
        points = np.asarray(detection.light_centers, float)
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) not in (2, 4)
                or not np.isfinite(points).all()):
            reasons.append("invalid_light_centers")
            continue
        if not math.isfinite(float(detection.confidence)) or detection.confidence < min_confidence:
            reasons.append("low_detector_confidence")
        components = [_component_id(labels, point) for point in points]
        if None in components or len(set(components)) != len(points):
            reasons.append("missing_or_merged_light_components")
            continue
        component_set = set(components)
        if all_components & component_set:
            reasons.append("shared_light_components_between_candidates")
        all_components.update(component_set)
        selected = stats[components]
        left = int(selected[:, cv2.CC_STAT_LEFT].min())
        top = int(selected[:, cv2.CC_STAT_TOP].min())
        right = int((selected[:, cv2.CC_STAT_LEFT] + selected[:, cv2.CC_STAT_WIDTH]).max())
        bottom = int((selected[:, cv2.CC_STAT_TOP] + selected[:, cv2.CC_STAT_HEIGHT]).max())
        if left <= padding or top <= padding or right >= width-padding or bottom >= height-padding:
            reasons.append("clipped_or_edge_touching_light_component")
        center = np.asarray(detection.center, float)
        if center.shape != (2,) or not np.isfinite(center).all():
            reasons.append("invalid_plate_center")
            continue
        # YOLO's class contract is the COMPLETE plate, not just lit strips.
        # Projected circle -> conservative square is a near-frontal geometric
        # approximation, especially when only the two active lamps are visible.
        radius = float(np.max(np.linalg.norm(points-center, axis=1))) * (
            PLATE_RADIUS_M/LIGHT_CENTER_RADIUS_M)
        if radius <= 0:
            reasons.append("invalid_plate_radius")
            continue
        proposed = [min(left-padding, math.floor(center[0]-radius-padding)),
                    min(top-padding, math.floor(center[1]-radius-padding)),
                    max(right+padding, math.ceil(center[0]+radius+padding)),
                    max(bottom+padding, math.ceil(center[1]+radius+padding))]
        if proposed[0] < 0 or proposed[1] < 0 or proposed[2] > width or proposed[3] > height:
            reasons.append("estimated_full_plate_is_clipped")
        bbox = [max(0, proposed[0]), max(0, proposed[1]),
                min(width, proposed[2]), min(height, proposed[3])]
        x0, y0, x1, y1 = bbox
        # Judge detail around the lamps, not the mostly dark extrapolated disk.
        patch = cv2.cvtColor(frame[max(0, top-padding):min(height, bottom+padding),
                                  max(0, left-padding):min(width, right+padding)], cv2.COLOR_BGR2GRAY)
        focus = float(cv2.Laplacian(patch, cv2.CV_64F).var()) if patch.size else 0.
        focus_values.append(focus)
        if focus < min_focus:
            reasons.append("blur_or_insufficient_local_detail")
        boxes.append(dict(class_id=0, class_name="rune_plate", state_hint=detection.state,
                          confidence=float(detection.confidence), pixel_xyxy=bbox,
                          yolo_xywh=[(x0+x1)/(2*width), (y0+y1)/(2*height),
                                     (x1-x0)/width, (y1-y0)/height],
                          component_ids=sorted(component_set), focus_variance=focus))
        boxes[-1]["geometry_approximation"] = (
            "two_light_front_view_plate" if len(points) == 2 else "four_light_front_view_plate")
    for index, box in enumerate(boxes):
        ax0, ay0, ax1, ay1 = box["pixel_xyxy"]
        for other in boxes[index+1:]:
            bx0, by0, bx1, by1 = other["pixel_xyxy"]
            intersection = max(0, min(ax1, bx1)-max(ax0, bx0)) * max(0, min(ay1, by1)-max(ay0, by0))
            smaller = min((ax1-ax0)*(ay1-ay0), (bx1-bx0)*(by1-by0))
            if smaller and intersection/smaller > .05:
                reasons.append("overlapping_conflicting_candidates")
    return boxes, detections, sorted(set(reasons)), min(focus_values, default=None)


def _preview(frame, boxes, reasons, path):
    image = frame.copy()
    for box in boxes:
        x0, y0, x1, y1 = box["pixel_xyxy"]
        cv2.rectangle(image, (x0, y0), (x1-1, y1-1), (0, 190, 255), 2)
    scale = min(1., 800/image.shape[1], 500/image.shape[0])
    image = cv2.resize(image, None, fx=scale, fy=scale)
    for index, reason in enumerate(["REVIEW - PSEUDO, NOT GROUND TRUTH"] + reasons[:4]):
        cv2.putText(image, reason, (8, 20+index*19), cv2.FONT_HERSHEY_SIMPLEX,
                    .42, (0, 220, 255), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 80]):
        raise OSError(f"Could not write preview: {path}")


def prepare_dataset(source, output, train_sessions, val_sessions, test_sessions,
                    color=None, min_confidence=.8, min_focus=12., padding=2,
                    max_review_previews=64):
    """Prepare pseudo labels; explicit session lists must be nonempty/disjoint.

    session.json.color overrides the fallback color. All accepted labels remain
    pseudo and require manual review. Empty labels require the explicit boolean
    session.json.verified_background=true, and are still marked pseudo metadata.
    """
    if not (0 <= min_confidence <= 1 and math.isfinite(min_focus) and min_focus >= 0):
        raise ValueError("Invalid confidence or focus threshold")
    if type(padding) is not int or padding < 0 or type(max_review_previews) is not int or max_review_previews < 0:
        raise ValueError("padding and max_review_previews must be nonnegative integers")
    assignments = dict(train=train_sessions, val=val_sessions, test=test_sessions)
    source, output, sessions, images, unassigned = _preflight(source, output, assignments, color)
    output.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        for prefix in ("images", "labels", "review/images", "review/previews"):
            (output/prefix/split).mkdir(parents=True, exist_ok=True)
    detectors = {name: Detector(name) for name in {s["color"] for s in sessions}}
    entries = []
    previews = 0
    summary = {split: dict(pseudo_images=0, pseudo_boxes=0, verified_background_images=0,
                          review_images=0) for split in SPLITS}
    review_reasons = Counter()
    for item in images:
        frame = cv2.imread(str(item["source"]), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Source changed or became unreadable after preflight: {item['source']}")
        boxes, detections, reasons, focus = _boxes(
            frame, detectors[item["color"]], min_confidence, min_focus, padding)
        background = not detections and item["verified_background"]
        if not detections and not background:
            reasons.append("no_detection_not_verified_background")
        if item["verified_background"] and detections:
            reasons.append("detection_conflicts_with_background_attestation")
        if item["cross_split_duplicate"]:
            reasons.append("identical_encoded_frame_in_multiple_splits")
        reasons = sorted(set(reasons))
        status = "review" if reasons else "pseudo"
        split, identifier = item["split"], item["image_id"]
        relative_image = Path("review/images" if reasons else "images")/split/(identifier+item["source"].suffix.lower())
        shutil.copy2(item["source"], output/relative_image)
        label_path = preview_path = None
        if status == "pseudo":
            label_path = Path("labels")/split/(identifier+".txt")
            lines = ["0 " + " ".join(f"{v:.8f}" for v in box["yolo_xywh"]) for box in boxes]
            (output/label_path).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            summary[split]["pseudo_images"] += 1
            summary[split]["pseudo_boxes"] += len(boxes)
            summary[split]["verified_background_images"] += int(background)
        else:
            summary[split]["review_images"] += 1
            review_reasons.update(reasons)
            if previews < max_review_previews:
                preview_path = Path("review/previews")/split/(identifier+".jpg")
                _preview(frame, boxes, reasons, output/preview_path)
                previews += 1
        entries.append(dict(source=str(item["source"]), source_sha256=item["sha256"],
                            session=item["session"], split=split, color=item["color"],
                            width=item["width"], height=item["height"], status=status,
                            label_status="pseudo_unreviewed", human_ground_truth=False,
                            background_attested=background, reasons=reasons,
                            output_image=str(relative_image),
                            output_label=None if label_path is None else str(label_path),
                            review_preview=None if preview_path is None else str(preview_path),
                            candidate_boxes=boxes, min_local_focus_variance=focus))
    yaml = ("# UNREVIEWED PSEUDO LABELS: manually verify every image before claiming ground truth.\n"
            f"path: {json.dumps(str(output), ensure_ascii=False)}\n"
            "train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: rune_plate\n")
    (output/"dataset.yaml").write_text(yaml, encoding="utf-8")
    manifest = dict(schema_version=1, source=str(source), output=str(output),
                    split_policy="Explicit whole sessions only; no frame-level random split.",
                    class_names={"0": "rune_plate"}, label_source="traditional_detector_pseudo",
                    label_definition="Approximate FULL circular plate bounds: center +/- maximum observed "
                                     "light-center radius * (0.0975/0.0475), enclosing full mask light extents. "
                                     "Near-frontal square approximation, especially uncertain for two lamps; "
                                     "manually inspect plate boundaries and perspective before training.",
                    human_ground_truth=False, manual_review_required=True, training_ready=False,
                    warning="Traditional CV can miss plates or make incorrect matches. Review every pseudo label "
                            "and rejected image; these labels are not manual truth or a trained model result.",
                    sessions=sessions, unassigned_sessions=unassigned, summary=summary,
                    totals={key: sum(s[key] for s in summary.values()) for key in summary["train"]},
                    review_reason_counts=dict(review_reasons), review_previews_written=previews,
                    parameters=dict(min_confidence=min_confidence, min_focus=min_focus,
                                    padding_px=padding, plate_radius_m=PLATE_RADIUS_M,
                                    light_center_radius_m=LIGHT_CENTER_RADIUS_M,
                                    max_review_previews=max_review_previews),
                    images=entries)
    (output/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train-sessions", nargs="+", required=True)
    parser.add_argument("--val-sessions", nargs="+", required=True)
    parser.add_argument("--test-sessions", nargs="+", required=True)
    parser.add_argument("--color", choices=("blue", "red"), default=None)
    parser.add_argument("--min-confidence", type=float, default=.8)
    parser.add_argument("--min-focus", type=float, default=12.)
    parser.add_argument("--max-review-previews", type=int, default=64)
    args = parser.parse_args()
    try:
        manifest = prepare_dataset(args.source, args.output, args.train_sessions,
                                   args.val_sessions, args.test_sessions, args.color,
                                   args.min_confidence, args.min_focus,
                                   max_review_previews=args.max_review_previews)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(2, f"Cannot prepare dataset: {error}\n")
    print(json.dumps(dict(output=manifest["output"], totals=manifest["totals"],
                          manual_review_required=True, human_ground_truth=False),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
