#!/usr/bin/env python3
"""Deterministic OFFLINE harsh variants of a projected-reference dataset.

Keeps original images, whole-session splits, labels, candidate boxes, state and
camera geometry. Review images NEVER acquire training labels. Variants simulate
noise, exposure, glare/bloom, linear blur and opaque occluders; they are not new
native Gazebo captures or human annotations. The 40% cap bounds the UNION of
ADDITIONAL opaque overlays in each box, not unknown pre-existing native occlusion.
Use train/val for model selection; held-out test variants remain test-only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil

import cv2
import numpy as np


SPLITS = ("train", "val", "test")
LABEL_SOURCE = "simulator_projected_approx"
MAX_OCCLUSION = .40


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _local_file(root, relative):
    if not isinstance(relative, str) or not relative:
        raise ValueError("dataset files need nonempty relative paths")
    path = (root/relative).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError(f"missing or nonlocal dataset file: {relative}")
    return path


def _visible_box(box, width, height):
    values = np.asarray(box, float)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError("candidate pixel_xyxy must be a finite 4-vector")
    x0, y0, x1, y1 = values
    if x1 <= x0 or y1 <= y0:
        raise ValueError("candidate boxes need positive area")
    clipped = [max(0., x0), max(0., y0), min(float(width), x1), min(float(height), y1)]
    return clipped if clipped[2] > clipped[0] and clipped[3] > clipped[1] else None


def box_occlusion_fraction(mask, box):
    """Integrate mask pixel cells over a continuous, possibly fractional box."""
    height, width = mask.shape
    clipped = _visible_box(box, width, height)
    if clipped is None:
        return 0.
    x0, y0, x1, y1 = clipped
    left, top, right, bottom = math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)
    xs, ys = np.arange(left, right), np.arange(top, bottom)
    wx = np.maximum(0., np.minimum(xs+1., x1)-np.maximum(xs, x0))
    wy = np.maximum(0., np.minimum(ys+1., y1)-np.maximum(ys, y0))
    occupied = (mask[top:bottom, left:right] > 0).astype(float)
    area = float(np.sum(occupied*wy[:, None]*wx[None, :]))
    return area/((x1-x0)*(y1-y0))


def _occlude(frame, boxes, rng, severity):
    height, width = frame.shape[:2]
    mask = np.zeros((height, width), np.uint8)
    visible = [b for raw in boxes if (b := _visible_box(raw, width, height)) is not None]
    requested = int(rng.integers(4, 8) if severity == "harsh" else rng.integers(7, 12))
    occluders = []
    for _ in range(requested*40):
        if len(occluders) >= requested:
            break
        if visible and rng.random() < .72:
            x0, y0, x1, y1 = visible[int(rng.integers(len(visible)))]
            bw, bh = x1-x0, y1-y0
            if rng.random() < .55:
                rw, rh = max(2., bw*rng.uniform(.06, .18)), max(3., bh*rng.uniform(.45, 1.1))
            else:
                rw, rh = max(3., bw*rng.uniform(.18, .42)), max(3., bh*rng.uniform(.18, .40))
            cx, cy = rng.uniform(x0, x1), rng.uniform(y0, y1)
        else:
            rw, rh = max(3., width*rng.uniform(.018, .14)), max(3., height*rng.uniform(.06, .30))
            cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        left, top = max(0, int(math.floor(cx-rw/2))), max(0, int(math.floor(cy-rh/2)))
        right, bottom = min(width, int(math.ceil(cx+rw/2))), min(height, int(math.ceil(cy+rh/2)))
        if right <= left or bottom <= top:
            continue
        before = mask[top:bottom, left:right].copy()
        if np.all(before):
            continue
        mask[top:bottom, left:right] = 1
        if any(box_occlusion_fraction(mask, b) > MAX_OCCLUSION+1e-12 for b in visible):
            mask[top:bottom, left:right] = before
            continue
        color = [int(v) for v in rng.integers(0, 256, 3)]
        frame[top:bottom, left:right] = color
        occluders.append(dict(pixel_xyxy=[left, top, right, bottom], color_bgr=color))
    fractions = [box_occlusion_fraction(mask, b) for b in boxes]
    return frame, dict(occluders=occluders, requested_occluders=requested,
                       occlusion_mask_pixels=int(mask.sum()),
                       additional_occlusion_fraction_per_box=fractions,
                       additional_occlusion_cap_per_box=MAX_OCCLUSION,
                       native_occlusion_fraction_unknown=True)


def augment_image(frame, boxes, seed, severity="harsh"):
    """Return same-size BGR uint8 pixels plus reproducible per-image parameters.

    No warp, resize or crop is performed; K and physical bounding boxes remain
    unchanged. Opaque rectangles are applied last so their cumulative footprint
    can be bounded exactly, separately from blur and photometric glare.
    """
    if severity not in ("harsh", "extreme"):
        raise ValueError("severity must be harsh or extreme")
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 8:
        raise ValueError("expected a BGR uint8 image at least 8x8")
    height, width = frame.shape[:2]
    for box in boxes:
        _visible_box(box, width, height)
    rng = np.random.default_rng(int(seed))
    extreme = severity == "extreme"
    gamma = float(rng.uniform(.35, 2.2) if extreme else rng.uniform(.55, 1.65))
    exposure = float(rng.uniform(.35, 2.25) if extreme else rng.uniform(.55, 1.6))
    work = np.power(frame.astype(np.float32)/255., gamma)*exposure
    yy, xx = np.ogrid[:height, :width]
    highlights = []
    for _ in range(int(rng.integers(2, 6) if extreme else rng.integers(1, 4))):
        cx, cy = float(rng.uniform(0, width)), float(rng.uniform(0, height))
        sx, sy = float(rng.uniform(.025, .17)*width), float(rng.uniform(.025, .20)*height)
        strength = float(rng.uniform(.9, 2.6) if extreme else rng.uniform(.55, 1.8))
        tint = rng.uniform(.78, 1., 3).astype(np.float32)
        spot = np.exp(-.5*(((xx-cx)/sx)**2+((yy-cy)/sy)**2)).astype(np.float32)
        work += spot[:, :, None]*tint*strength
        highlights.append(dict(center_px=[cx, cy], sigma_px=[sx, sy], strength=strength,
                               tint_bgr=[float(x) for x in tint]))
    # A centered line kernel changes neither image dimensions nor pixel geometry.
    kernel_size = int(rng.choice([11, 15, 19, 23, 25]) if extreme else rng.choice([5, 7, 9, 11, 13]))
    angle = float(rng.uniform(0, math.pi))
    kernel = np.zeros((kernel_size, kernel_size), np.float32)
    mid = (kernel_size-1)/2
    dx, dy = mid*math.cos(angle), mid*math.sin(angle)
    start = (int(round(mid-dx)), int(round(mid-dy)))
    end = (int(round(mid+dx)), int(round(mid+dy)))
    cv2.line(kernel, start, end, 1., 1)
    kernel /= kernel.sum()
    work = cv2.filter2D(work, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
    noise_sigma = float(rng.uniform(25., 50.) if extreme else rng.uniform(12., 27.))
    work += rng.normal(0., noise_sigma/255., work.shape).astype(np.float32)
    result = np.rint(np.clip(work, 0., 1.)*255.).astype(np.uint8)
    salt_pepper = float(rng.uniform(.02, .065) if extreme else rng.uniform(.008, .03))
    impulses = rng.random((height, width))
    result[impulses < salt_pepper/2] = 0
    result[(impulses >= salt_pepper/2) & (impulses < salt_pepper)] = 255
    result, occlusion = _occlude(result, boxes, rng, severity)
    parameters = dict(enabled=True, method="offline_harsh_photometric_and_occlusion_v1",
                      severity=severity, seed=int(seed), geometry_changed=False, K_unchanged=True,
                      order=["gamma_exposure", "local_glare_bloom", "linear_motion_blur",
                             "gaussian_readout_noise", "salt_pepper", "opaque_occlusion"],
                      gamma=gamma, exposure_multiplier=exposure, highlights=highlights,
                      motion_blur_kernel_size=kernel_size, motion_blur_angle_rad=angle,
                      gaussian_sigma_8bit=noise_sigma, salt_pepper_fraction=salt_pepper,
                      **occlusion)
    return result, parameters


def _check_label(path, item, width, height):
    lines = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    boxes = item.get("candidate_boxes", [])
    if len(lines) != len(boxes):
        raise ValueError("label rows and candidate_boxes counts differ")
    for line, box in zip(lines, boxes):
        if len(line) != 5 or line[0] != "0":
            raise ValueError("only class 0 rune_plate labels are supported")
        values = np.asarray([float(x) for x in line[1:]], float)
        if (not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1)
                or values[2] <= 0 or values[3] <= 0):
            raise ValueError("invalid normalized label coordinates")
        cx, cy, bw, bh = values*[width, height, width, height]
        pixel = [cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2]
        if min(pixel[:2]) < -.5 or pixel[2] > width+.5 or pixel[3] > height+.5:
            raise ValueError("an accepted label extends beyond the image")
        if box.get("class_name") != "rune_plate" or not np.allclose(pixel, box["pixel_xyxy"], atol=.5, rtol=0):
            raise ValueError("label coordinates disagree with projected metadata")
        if box.get("state_hint") not in ("pending", "active", "activated"):
            raise ValueError("accepted projected boxes must have a lit reference state")
    if not lines and item.get("background_attested") is not True:
        raise ValueError("an accepted empty label needs background_attested=true")


def _preflight(source, output, variants, severity):
    source, output = Path(source).expanduser().resolve(), Path(output).expanduser().resolve()
    if not source.is_dir() or not (source/"manifest.json").is_file():
        raise ValueError("source must be a projected dataset containing manifest.json")
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("source and output must be separate without nesting")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("refusing to overwrite a nonempty output")
    if type(variants) is not int or not 0 <= variants <= 16 or severity not in ("harsh", "extreme", "mixed"):
        raise ValueError("variants must be 0..16 and severity harsh/extreme/mixed")
    raw = (source/"manifest.json").read_bytes()
    manifest = json.loads(raw)
    if manifest.get("label_source") != LABEL_SOURCE or manifest.get("human_ground_truth") is not False:
        raise ValueError("only explicit simulator_projected_approx non-human datasets are supported")
    if not isinstance(manifest.get("images"), list) or not manifest["images"]:
        raise ValueError("manifest.images must be a nonempty list")
    session_splits, prepared, used = {}, [], set()
    for index, item in enumerate(manifest["images"]):
        split, session = item.get("split"), item.get("session")
        if split not in SPLITS or not isinstance(session, str) or not session:
            raise ValueError("every frame needs a valid session and split")
        previous = session_splits.setdefault(session, split)
        if previous != split:
            raise ValueError("the same session appears in multiple splits")
        if item.get("status") not in (LABEL_SOURCE, "review") or item.get("human_ground_truth") is not False:
            raise ValueError("unsupported source image status")
        image = _local_file(source, item.get("output_image"))
        if image in used:
            raise ValueError("duplicate source image entries")
        used.add(image)
        frame = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"unreadable source image: {image}")
        height, width = frame.shape[:2]
        if width != item.get("width") or height != item.get("height"):
            raise ValueError("declared image size differs from actual pixels")
        boxes = item.get("candidate_boxes", [])
        if not isinstance(boxes, list):
            raise ValueError("candidate_boxes must be a list")
        for box in boxes:
            _visible_box(box["pixel_xyxy"], width, height)
        if item["status"] == "review":
            if item.get("output_label") is not None:
                raise ValueError("review frames must not have training labels")
            label = None
        else:
            label = _local_file(source, item.get("output_label"))
            _check_label(label, item, width, height)
        prepared.append(dict(index=index, item=item, image=image, label=label,
                             image_sha256=_sha(image), label_sha256=_sha(label) if label else None))
    for session in manifest.get("sessions", []):
        name, split = session.get("name"), session.get("split")
        if name in session_splits and split != session_splits[name]:
            raise ValueError("session metadata disagrees with image split")
    return source, output, manifest, raw, prepared


def _derived_seed(global_seed, item, variant):
    key = json.dumps([int(global_seed), item["session"], item["output_image"], variant], ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")


def augment_dataset(source, output, variants=2, seed=20261203, severity="harsh"):
    """Keep each input plus variants in its original split; write a new dataset."""
    source, output, original, manifest_bytes, prepared = _preflight(source, output, variants, severity)
    output.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        for prefix in ("images", "labels", "review/images"):
            (output/prefix/split).mkdir(parents=True, exist_ok=True)
    (output/"upstream_manifest.json").write_bytes(manifest_bytes)
    entries = []
    summary = {split: dict(projected_images=0, projected_boxes=0, hard_negative_images=0,
                          review_images=0, retained_input_images=0, offline_augmented_images=0)
               for split in SPLITS}
    reasons = Counter()
    for prepared_item in prepared:
        item = prepared_item["item"]
        image, label = prepared_item["image"], prepared_item["label"]
        if _sha(image) != prepared_item["image_sha256"] or (label and _sha(label) != prepared_item["label_sha256"]):
            raise ValueError("input changed after preflight")
        frame = cv2.imread(str(image), cv2.IMREAD_COLOR)
        review, split = item["status"] == "review", item["split"]
        stem = f"{image.stem[:96]}__r{prepared_item['index']:06d}"
        boxes = [box["pixel_xyxy"] for box in item.get("candidate_boxes", [])]
        for variant in range(variants+1):
            retained = variant == 0
            suffix = image.suffix.lower() if retained else ".jpg"
            name = stem+("__original" if retained else f"__aug{variant:02d}")+suffix
            relative_image = Path("review/images" if review else "images")/split/name
            relative_label = None if review else Path("labels")/split/(Path(name).stem+".txt")
            new = copy.deepcopy(item)
            if retained:
                shutil.copyfile(image, output/relative_image)
                augmentation = dict(enabled=False, severity="original", method="retained_input", geometry_changed=False,
                                    K_unchanged=True, additional_occlusion_cap_per_box=0.,
                                    storage_format=image.suffix.lower().lstrip('.'), original_bytes_retained=True,
                                    lossy_reencoding=False)
                image_origin = "native_gazebo_camera" if item.get("native_capture", True) else "upstream_derived_retained"
            else:
                aug_seed = _derived_seed(seed, item, variant)
                actual_severity = ("harsh" if variant % 2 else "extreme") if severity == "mixed" else severity
                altered, augmentation = augment_image(frame, boxes, aug_seed, actual_severity)
                if not cv2.imwrite(str(output/relative_image), altered, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                    raise OSError("could not write augmented JPEG")
                augmentation.update(storage_format="jpeg", jpeg_quality=92, lossy_reencoding=True,
                                    original_bytes_retained=False)
                image_origin = "offline_augmented"
            if relative_label is not None:
                shutil.copyfile(label, output/relative_label)
            output_digest = _sha(output/relative_image)
            new.update(source=str(output/relative_image), source_sha256=output_digest,
                       upstream_source=str(image), upstream_source_sha256=prepared_item["image_sha256"],
                       upstream_entry_source=item.get("source"),
                       upstream_entry_source_sha256=item.get("source_sha256"),
                       output_image=str(relative_image), output_label=None if review else str(relative_label),
                       output_sha256=output_digest, review_preview=None,
                       image_origin=image_origin,
                       augmentation_severity=augmentation["severity"],
                       native_capture=retained and bool(item.get("native_capture", True)),
                       augmentation=augmentation,
                       provenance=dict(source_projected_dataset=str(source), source_manifest_image_index=prepared_item["index"],
                                       source_projected_image_sha256=prepared_item["image_sha256"],
                                       source_label_sha256=prepared_item["label_sha256"],
                                       variant_index=variant, diagnostic_only=review,
                                       label_coordinates_changed=False, session_split_unchanged=True))
            if relative_label is not None:
                new["output_label_sha256"] = _sha(output/relative_label)
            entries.append(new)
            stats = summary[split]
            stats["retained_input_images" if retained else "offline_augmented_images"] += 1
            if review:
                stats["review_images"] += 1
                reasons.update(item.get("reasons", []))
            else:
                stats["projected_images"] += 1
                stats["projected_boxes"] += len(boxes)
                stats["hard_negative_images"] += int(bool(item.get("hard_negative", False)))
    manifest = copy.deepcopy(original)
    parameters = copy.deepcopy(original.get("parameters", {}))
    parameters["offline_augmentation"] = dict(variants=variants, seed=int(seed), severity=severity)
    manifest.update(source=str(source), output=str(output),
                    upstream_source=original.get("source"), source_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                    upstream_manifest_copy="upstream_manifest.json", parameters=parameters,
                    human_ground_truth=False, training_ready=False, manual_review_required=True,
                    offline_augmentation=dict(enabled=True, method="offline_harsh_photometric_and_occlusion_v1",
                        variants_per_source=variants, seed=int(seed), severity=severity,
                        retain_input_images=True, source_images=len(prepared), output_images=len(entries),
                        native_capture_equivalent=False, additional_occlusion_cap_per_box=MAX_OCCLUSION,
                        augmented_storage_format="jpeg", jpeg_quality=92,
                        opencv_version=cv2.__version__, numpy_version=np.__version__,
                        native_occlusion_fraction_unknown=True, K_unchanged=True, geometry_changed=False,
                        test_used_for_model_selection=False,
                        warning="Offline synthetic stress variants are not additional native captures. "
                                "Photometric glare can erase detail despite the opaque-overlay area bound."),
                    summary=summary, totals={key: sum(s[key] for s in summary.values()) for key in summary["train"]},
                    review_reason_counts=dict(reasons), review_previews_written=0, images=entries)
    manifest["limitations"] = list(original.get("limitations", []))+[
        "Offline stress variants keep approximate projected boxes; strong noise, bloom or blur may hide details.",
        "The 40% cap covers only cumulative additional opaque occluders, not unknown native scene occlusion.",
        "Retained and augmented relatives remain in their original whole-session split; test is held out."]
    (output/"dataset.yaml").write_text(
        "# OFFLINE AUGMENTED SIMULATOR PROJECTION APPROXIMATION; NOT HUMAN GROUND TRUTH.\n"
        f"path: {json.dumps(str(output), ensure_ascii=False)}\n"
        "train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: rune_plate\n", encoding="utf-8")
    (output/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    if (source/"manifest.json").read_bytes() != manifest_bytes:
        raise ValueError("source manifest changed during augmentation")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--variants", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--severity", choices=("harsh", "extreme", "mixed"), default="harsh")
    args = parser.parse_args(argv)
    try:
        result = augment_dataset(args.source, args.output, args.variants, args.seed, args.severity)
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as error:
        parser.exit(2, f"Cannot augment projected dataset: {error}\n")
    print(json.dumps(dict(output=result["output"], totals=result["totals"],
                          offline_augmentation=result["offline_augmentation"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
