"""Final held-out test evaluation against SIMULATOR PROJECTED APPROX labels.

This is not human-ground-truth evaluation, mAP, or a closed-loop firing test.
Review frames are recorded but excluded. This tool never selects weights,
searches thresholds, trains a model, or downloads a model. Freeze weights and
settings using train/val before running it once on the held-out test sessions.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from energy_aim.hybrid_detector import HybridDetector, Proposal, UltralyticsProposals

LABEL_SOURCE = 'simulator_projected_approx'
IOU_THRESHOLD = .5


def box_iou(a, b):
    ax0, ay0, ax1, ay1 = map(float, a)
    bx0, by0, bx1, by1 = map(float, b)
    intersection = max(0., min(ax1, bx1) - max(ax0, bx0)) * max(0., min(ay1, by1) - max(ay0, by0))
    aa = max(0., ax1 - ax0) * max(0., ay1 - ay0)
    bb = max(0., bx1 - bx0) * max(0., by1 - by0)
    union = aa + bb - intersection
    return intersection / union if union > 0 else 0.


def one_to_one_matching(quality, eligible):
    """Maximum-cardinality bipartite matching; deterministic quality tie order.

    Rows are predictions, columns are reference objects. This is one-to-one
    point/box matching at a fixed operating point, not COCO AP matching.
    """
    quality = np.asarray(quality, dtype=float)
    eligible = np.asarray(eligible, dtype=bool)
    if quality.ndim != 2 or eligible.shape != quality.shape:
        raise ValueError('quality and eligible must have the same matrix shape')
    adjacency = [sorted(np.flatnonzero(eligible[i]).tolist(),
                        key=lambda j: (-quality[i, j], j)) for i in range(len(quality))]
    assigned = {}
    def augment(row, seen):
        for column in adjacency[row]:
            if column in seen:
                continue
            seen.add(column)
            if column not in assigned or augment(assigned[column], seen):
                assigned[column] = row
                return True
        return False
    for row in range(len(quality)):
        augment(row, set())
    return sorted((row, column) for column, row in assigned.items())


def proposal_metrics(proposals, references):
    matrix = np.zeros((len(proposals), len(references)), dtype=float)
    for i, proposal in enumerate(proposals):
        for j, reference in enumerate(references):
            if proposal.class_name == reference['class_name']:
                matrix[i, j] = box_iou(proposal.xyxy, reference['pixel_xyxy'])
    matches = one_to_one_matching(matrix, matrix >= IOU_THRESHOLD)
    return dict(tp=len(matches), fp=len(proposals) - len(matches),
                fn=len(references) - len(matches),
                matches=[dict(prediction=i, reference=j, iou=float(matrix[i, j])) for i, j in matches])


def canonical_state(raw):
    if raw == 'pending':
        return 'pending'
    if raw in ('active', 'activated'):
        return 'activated'
    raise ValueError(f'Expected a lit pending/active reference state, got {raw!r}')


def center_state_metrics(detections, references):
    # Accepted reference objects are lit physical plates only. Dark, stable
    # accepted frames have no boxes and act as projected-reference negatives.
    matrix = np.zeros((len(detections), len(references)), dtype=float)
    eligible = np.zeros_like(matrix, dtype=bool)
    for i, detection in enumerate(detections):
        x, y = map(float, detection.center)
        for j, reference in enumerate(references):
            x0, y0, x1, y1 = reference['pixel_xyxy']
            eligible[i, j] = x0 <= x < x1 and y0 <= y < y1
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            distance = math.hypot((x - cx) / max(x1 - x0, 1.), (y - cy) / max(y1 - y0, 1.))
            matrix[i, j] = -distance
    pairs = one_to_one_matching(matrix, eligible)
    matches = [dict(prediction=i, reference=j, raw_reference_state=references[j]['state_raw'],
                    expected_state=canonical_state(references[j]['state_raw']),
                    predicted_state=detections[i].state,
                    state_correct=detections[i].state == canonical_state(references[j]['state_raw']))
               for i, j in pairs]
    correct = sum(m['state_correct'] for m in matches)
    return dict(center_tp=len(pairs), center_fp=len(detections) - len(pairs),
                center_fn=len(references) - len(pairs), state_correct=correct,
                state_compared=len(pairs), state_mismatches=len(pairs) - correct,
                strict_state_tp=correct, strict_state_fp=len(detections) - correct,
                strict_state_fn=len(references) - correct, matches=matches)


def _safe_file(root, relative):
    path = (root / str(relative)).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError(f'Missing or nonlocal dataset file: {relative}')
    return path


def _sha256(path):
    hasher = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def _references(root, item, width, height):
    if not item.get('output_label'):
        raise ValueError('Accepted frame needs an output_label, including an empty negative label')
    label = _safe_file(root, item['output_label'])
    lines = [line.split() for line in label.read_text().splitlines() if line.strip()]
    metadata = item.get('candidate_boxes', [])
    if len(lines) != len(metadata):
        raise ValueError('Projected label rows and candidate_boxes must have equal counts')
    result = []
    for line, source in zip(lines, metadata):
        if len(line) != 5 or int(line[0]) != 0:
            raise ValueError('Evaluation expects one rune_plate class with class_id 0')
        values = np.array(list(map(float, line[1:])), dtype=float)
        if (not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1)
                or values[2] <= 0 or values[3] <= 0):
            raise ValueError('Invalid normalized projected label box')
        cx, cy, bw, bh = values * [width, height, width, height]
        box = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
        if min(box[:2]) < -.5 or box[2] > width + .5 or box[3] > height + .5:
            raise ValueError('Projected label extends beyond frame')
        declared = np.asarray(source.get('pixel_xyxy'), dtype=float)
        if declared.shape != (4,) or not np.allclose(box, declared, atol=.5, rtol=0):
            raise ValueError('Label rows differ from projected metadata or are reordered')
        if source.get('class_name') != 'rune_plate':
            raise ValueError('Projected class_name must be rune_plate')
        raw = source.get('state_hint')
        canonical_state(raw)
        result.append(dict(class_name='rune_plate', plate_id=source.get('plate_id'),
                           pixel_xyxy=[float(x) for x in box], state_raw=raw,
                           gt_source=LABEL_SOURCE, human_ground_truth=False))
    if not result and item.get('background_attested') is not True:
        raise ValueError('An accepted empty label needs background_attested=true')
    return result


def load_test_entries(dataset):
    root = Path(dataset).expanduser().resolve()
    manifest_path = root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('label_source') != LABEL_SOURCE or manifest.get('human_ground_truth') is not False:
        raise ValueError('Only explicitly simulator_projected_approx, non-human labels are supported')
    entries = manifest.get('images')
    if not isinstance(entries, list):
        raise ValueError('manifest.images must be a list')
    split_sessions = {}
    for item in entries:
        split_sessions.setdefault(item.get('session'), set()).add(item.get('split'))
    if any(len(splits) > 1 for splits in split_sessions.values()):
        raise ValueError('The same session appears in multiple splits')
    test = [item for item in entries if item.get('split') == 'test']
    if not test:
        raise ValueError('No held-out test entries exist')
    for item in test:
        if item.get('human_ground_truth') is not False:
            raise ValueError('Each test entry must explicitly state human_ground_truth=false')
        if item.get('status') not in (LABEL_SOURCE, 'review'):
            raise ValueError('Unknown test status; do not mix pseudo/human labels into this evaluation')
        if (not isinstance(item.get('reasons', []), list)
                or any(not isinstance(reason, str) for reason in item.get('reasons', []))):
            raise ValueError('Each frame reasons field must be a list of strings')
    return root, manifest_path, manifest, test


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _with_rates(counts, tp='tp', fp='fp', fn='fn'):
    return dict(**counts, precision=_rate(counts[tp], counts[tp] + counts[fp]),
                recall=_rate(counts[tp], counts[tp] + counts[fn]))


def _latency(values):
    if not values:
        return dict(frames=0, mean_ms=None, median_ms=None, p95_ms=None, max_ms=None)
    array = np.array(values, dtype=float)
    return dict(frames=len(values), mean_ms=float(array.mean()), median_ms=float(np.median(array)),
                p95_ms=float(np.percentile(array, 95)), max_ms=float(array.max()))


def _condition_summaries(records):
    """Stratify the same frozen run; review rows never contribute to PR."""
    result = {}
    for severity in ('original', 'harsh', 'extreme'):
        rows = [row for row in records if row['augmentation_severity'] == severity]
        if not rows:
            continue
        eligible = [row for row in rows if row['evaluation_included']]
        review = [row for row in rows if row['diagnostic_only']]
        proposals = {key: sum(row['proposal_metrics'][key] for row in eligible)
                     for key in ('tp', 'fp', 'fn')}
        centers = {key: sum(row['center_state_metrics']['center_' + key] for row in eligible)
                   for key in ('tp', 'fp', 'fn')}
        strict = {key: sum(row['center_state_metrics']['strict_state_' + key] for row in eligible)
                  for key in ('tp', 'fp', 'fn')}
        correct = sum(row['center_state_metrics']['state_correct'] for row in eligible)
        compared = sum(row['center_state_metrics']['state_compared'] for row in eligible)
        reasons = Counter()
        for row in review:
            reasons.update(set(row['reasons']) or {'unspecified_review_reason'})
        result[severity] = dict(
            frames=dict(total=len(rows), metric_eligible=len(eligible),
                        eligible_fraction=_rate(len(eligible), len(rows)), excluded_review=len(review)),
            image_origin_frame_counts=dict(Counter(row['image_origin'] for row in rows)),
            reference_count=sum(row['reference_count'] for row in eligible),
            proposal_pr_against_projected_reference=_with_rates(proposals),
            cv_center_pr_against_projected_lit_reference=_with_rates(centers),
            cv_state_consistency=dict(correct=correct, compared=compared, mismatches=compared - correct,
                                      accuracy=_rate(correct, compared)),
            cv_center_and_state_pr=_with_rates(strict),
            review_reason_frame_counts=dict(reasons),
            review_inference_diagnostics=dict(
                frames=len(review), proposal_count_total=sum(row['proposal_count'] for row in review),
                cv_refined_count_total=sum(row['cv_refined_count'] for row in review), accuracy_computed=False),
            frontend_wall_latency=_latency([row['frontend_wall_ms'] for row in rows]))
    return result


def select_preview_indices(entries, budget):
    """Half review/hard metadata, half uniform eligible; independent of predictions.

    Extra slots go to the other group if one group has fewer frames. Review
    hardness here means more distinct exclusion reasons, not a model score.
    """
    accepted = [i for i, item in enumerate(entries) if item['status'] == LABEL_SOURCE]
    review = sorted((i for i, item in enumerate(entries) if item['status'] == 'review'),
                    key=lambda i: (-len(set(entries[i].get('reasons', []))), i))
    budget = min(budget, len(entries))
    review_count = min(len(review), (budget + 1) // 2)
    accepted_count = min(len(accepted), budget - review_count)
    review_count = min(len(review), budget - accepted_count)
    chosen = set(review[:review_count])
    if accepted_count:
        positions = np.linspace(0, len(accepted) - 1, accepted_count, dtype=int)
        chosen.update(accepted[int(i)] for i in positions)
    return chosen


def _preview(frame, detector, detections, proposals, references, path, caption):
    marked = detector.annotate(frame, detections)
    for proposal in proposals:
        x0, y0, x1, y1 = np.rint(proposal.xyxy).astype(int)
        cv2.rectangle(marked, (x0, y0), (x1, y1), (0, 150, 255), 1)
        cv2.putText(marked, f'YOLO {proposal.confidence:.2f}', (max(1, x0), max(18, y0 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 150, 255), 1, cv2.LINE_AA)
    for reference in references:
        x0, y0, x1, y1 = np.rint(reference['pixel_xyxy']).astype(int)
        cv2.rectangle(marked, (x0, y0), (x1, y1), (220, 100, 190), 1)
        text = f"REF APPROX {reference['plate_id']} {reference['state_raw']}"
        cv2.putText(marked, text, (max(1, x0), min(marked.shape[0] - 5, y1 + 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, .40, (220, 100, 190), 1, cv2.LINE_AA)
    cv2.rectangle(marked, (0, 0), (marked.shape[1], 51), (20, 20, 20), -1)
    cv2.putText(marked, 'SIMULATOR PROJECTED APPROX - NOT HUMAN GROUND TRUTH', (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, .48, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(marked, caption, (10, 42), cv2.FONT_HERSHEY_SIMPLEX, .45, (230, 230, 230), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), marked, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError(f'Could not write preview {path}')
    return marked


def _contactsheet(images, path, captions=None):
    if not images:
        return
    tiles = []
    for index, image in enumerate(images):
        height = round(image.shape[0] * 480 / image.shape[1])
        tile = np.full((height + 30, 480, 3), 20, np.uint8)
        tile[30:] = cv2.resize(image, (480, height))
        title = captions[index] if captions else f'PROJECTED APPROX PREVIEW {index + 1}'
        cv2.putText(tile, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .48,
                    (235, 235, 235), 1, cv2.LINE_AA)
        tiles.append(tile)
    th = max(t.shape[0] for t in tiles)
    columns = min(2, len(tiles))
    rows = math.ceil(len(tiles) / columns)
    sheet = np.full((th * rows, 480 * columns, 3), 25, np.uint8)
    for i, tile in enumerate(tiles):
        y, x = (i // columns) * th, (i % columns) * 480
        sheet[y:y + tile.shape[0], x:x + 480] = tile
    if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError(f'Could not write contact sheet {path}')


def evaluate_dataset(dataset, output, proposal_provider, *, color=None, padding=.2,
                     max_previews=6, inference_source='injected_test_provider', model_info=None):
    """Metrics use eligible references; review frames receive diagnostics only."""
    root, manifest_path, manifest, entries = load_test_entries(dataset)
    output = Path(output).expanduser().resolve()
    if output == root or root in output.parents or output in root.parents:
        raise ValueError('Evaluation output must be separate from the dataset directory')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Refusing to overwrite nonempty evaluation output')
    if type(max_previews) is not int or max_previews < 0:
        raise ValueError('max_previews must be a nonnegative integer')
    if color not in (None, 'blue', 'red'):
        raise ValueError('color must be blue or red')
    output.mkdir(parents=True, exist_ok=True)
    preview_dir = output / 'previews'
    preview_dir.mkdir(exist_ok=True)
    detector_by_color = {}
    recorder = {'proposals': []}
    def record_proposals(frame):
        recorder['proposals'] = list(proposal_provider(frame))
        return recorder['proposals']
    accepted_ids = [i for i, item in enumerate(entries) if item['status'] == LABEL_SOURCE]
    review_ids = [i for i, item in enumerate(entries) if item['status'] == 'review']
    preview_indices = select_preview_indices(entries, max_previews)
    review_reasons = Counter()
    for i in review_ids:
        review_reasons.update(set(entries[i].get('reasons', [])) or {'unspecified_review_reason'})
    proposal_counts = Counter(tp=0, fp=0, fn=0)
    cv_counts = Counter(center_tp=0, center_fp=0, center_fn=0, state_correct=0,
                        state_compared=0, state_mismatches=0, strict_state_tp=0,
                        strict_state_fp=0, strict_state_fn=0)
    raw_states = Counter()
    latencies, eligible_latencies, review_latencies = [], [], []
    previews = []
    preview_captions = []
    records = []
    for index, item in enumerate(entries):
        severity = item.get('augmentation_severity', 'original')
        origin = item.get('image_origin', 'unspecified')
        if severity not in ('original', 'harsh', 'extreme'):
            raise ValueError('augmentation_severity must be original, harsh, or extreme')
        if not isinstance(origin, str) or not origin:
            raise ValueError('image_origin must be a nonempty string')
        row = dict(session=item['session'], split='test', output_image=item['output_image'],
                   image_origin=origin, augmentation_severity=severity,
                   condition_metadata_explicit='image_origin' in item and 'augmentation_severity' in item,
                   status=item['status'], gt_source=LABEL_SOURCE, human_ground_truth=False,
                   annotation_quality='unreviewed_simulator_projection_approximation',
                   evaluation_included=item['status'] == LABEL_SOURCE,
                   diagnostic_only=item['status'] == 'review',
                   reasons=item.get('reasons', []))
        if not row['evaluation_included']:
            row['exclusion'] = 'review_frame_not_used_as_ground_truth'
        source = _safe_file(root, item['output_image'])
        source_sha256 = _sha256(source)
        if item.get('source_sha256') and item['source_sha256'] != source_sha256:
            raise ValueError('Held-out image bytes differ from manifest source_sha256')
        frame = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f'Could not read held-out frame {source}')
        h, w = frame.shape[:2]
        if item.get('width') != w or item.get('height') != h:
            raise ValueError('Manifest dimensions differ from original held-out image')
        references = _references(root, item, w, h) if row['evaluation_included'] else None
        side = item.get('color', color)
        if side not in ('blue', 'red'):
            raise ValueError('Every diagnostic/evaluated frame needs a color or --color fallback')
        if side not in detector_by_color:
            detector_by_color[side] = HybridDetector(side, proposal_provider=record_proposals, padding=padding)
        detector = detector_by_color[side]
        began = time.perf_counter()
        detections = detector.detect(frame)
        elapsed = (time.perf_counter() - began) * 1000
        proposals = recorder['proposals']
        pm = cm = None
        if row['evaluation_included']:
            pm = proposal_metrics(proposals, references)
            cm = center_state_metrics(detections, references)
            proposal_counts.update({k: pm[k] for k in ('tp', 'fp', 'fn')})
            cv_counts.update({k: cm[k] for k in cv_counts})
            raw_states.update(r['state_raw'] for r in references)
            eligible_latencies.append(elapsed)
        else:
            review_latencies.append(elapsed)
        latencies.append(elapsed)
        row.update(color=side, width=w, height=h, source_sha256=source_sha256,
                   reference_count=None if references is None else len(references),
                   background_attested=item.get('background_attested', False),
                   reference_boxes=references,
                   proposals=[dict(xyxy=list(p.xyxy), confidence=float(p.confidence), class_name=p.class_name)
                              for p in proposals], proposal_count=len(proposals),
                   rois=[list(roi) for roi in detector.last_rois], roi_count=len(detector.last_rois),
                   cv_refined_count=len(detections),
                   detections=[dict(state=d.state, center=d.center.tolist(), light_centers=d.light_centers.tolist(),
                                    geometry_confidence=float(d.confidence)) for d in detections],
                   frontend_wall_ms=elapsed, proposal_metrics=pm, center_state_metrics=cm)
        if index in preview_indices:
            relative = f'previews/test_{index:05d}.jpg'
            group = 'REVIEW EXCLUDED FROM METRICS' if row['diagnostic_only'] else 'ELIGIBLE APPROX REFERENCE'
            marked = _preview(frame, detector, detections, proposals, references or [], output / relative,
                              f'{group} {index}  proposals={len(proposals)} CV={len(detections)}  {elapsed:.1f} ms')
            previews.append(marked)
            preview_captions.append(('REVIEW EXCLUDED' if row['diagnostic_only'] else 'ELIGIBLE APPROX') + f'  FRAME {index}')
            row['preview'] = relative
        records.append(row)
    center = dict(tp=cv_counts['center_tp'], fp=cv_counts['center_fp'], fn=cv_counts['center_fn'])
    strict = dict(tp=cv_counts['strict_state_tp'], fp=cv_counts['strict_state_fp'], fn=cv_counts['strict_state_fn'])
    report = dict(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(),
                  protocol='final_holdout_test_only_no_weight_or_threshold_selection',
                  evaluation_type='offline_detection_against_projected_approximation_not_firing',
                  gt_source=LABEL_SOURCE, human_ground_truth=False,
                  limitations=['Not human-reviewed ground truth; projection and visibility approximations remain.',
                               'Metrics cover only the reported eligible fraction. Hard review frames remain outside accuracy metrics.',
                               'Review inference counts/latencies are diagnostics only, not accuracy or negative labels.',
                               'Not mAP and not proof of native closed-loop stage completion.',
                               'First frontend latency may include model loading and warmup; image IO/overlays excluded.'],
                  dataset=str(root), manifest_sha256=_sha256(manifest_path),
                  inference_source=inference_source, model=model_info,
                  parameters=dict(iou_threshold=IOU_THRESHOLD, padding_per_side=padding,
                                  box_matching='maximum_cardinality_one_to_one_iou_ge_0.5',
                                  center_matching='maximum_cardinality_one_to_one_inside_lit_reference_bbox',
                                  state_comparison='pending->pending; active/activated->activated',
                                  cv_quality_threshold='all emitted geometry detections; no additional gate',
                                  preview_selection='half review by exclusion-reason count, half uniformly spaced eligible; prediction-independent'),
                  frames=dict(test_entries=len(entries),
                              test_original_images=sum(row['augmentation_severity'] == 'original' for row in records),
                              offline_augmented_images=sum(row['image_origin'] == 'offline_augmented' for row in records),
                              distinct_original_test_frames=len({(row['session'], row['output_image']) for row in records
                                                                 if row['augmentation_severity'] == 'original'}),
                              evaluated=len(accepted_ids), metric_eligible=len(accepted_ids),
                              eligible_fraction=_rate(len(accepted_ids), len(entries)),
                              excluded_review=len(review_ids), review_diagnostic_frames=len(review_ids),
                              inference_processed_total=len(latencies)),
                  review_reason_frame_counts=dict(review_reasons),
                  image_origin_frame_counts=dict(Counter(row['image_origin'] for row in records)),
                  condition_metadata_missing_frames=sum(not row['condition_metadata_explicit'] for row in records),
                  by_condition=_condition_summaries(records),
                  review_inference_diagnostics=dict(
                      frames=len(review_ids),
                      proposal_count_total=sum(row['proposal_count'] for row in records if row['diagnostic_only']),
                      cv_refined_count_total=sum(row['cv_refined_count'] for row in records if row['diagnostic_only']),
                      accuracy_computed=False, reference_boxes_used=False),
                  reference_raw_state_counts=dict(raw_states),
                  proposal_pr_against_projected_reference=_with_rates(dict(proposal_counts)),
                  cv_center_pr_against_projected_lit_reference=_with_rates(center),
                  cv_state_consistency=dict(correct=cv_counts['state_correct'], compared=cv_counts['state_compared'],
                                            mismatches=cv_counts['state_mismatches'],
                                            accuracy=_rate(cv_counts['state_correct'], cv_counts['state_compared'])),
                  cv_center_and_state_pr=_with_rates(strict),
                  frontend_wall_latency=_latency(latencies),
                  frontend_wall_latency_excluding_first_frame=_latency(latencies[1:]),
                  frontend_wall_latency_metric_eligible=_latency(eligible_latencies),
                  frontend_wall_latency_review_diagnostic=_latency(review_latencies),
                  preview_count=len(previews),
                  preview_groups=dict(review=sum(entries[i]['status'] == 'review' for i in preview_indices),
                                      eligible=sum(entries[i]['status'] == LABEL_SOURCE for i in preview_indices)),
                  frame_records='frames.jsonl')
    _contactsheet(previews, output / 'contactsheet.jpg', preview_captions)
    with open(output / 'frames.jsonl', 'x', encoding='utf-8') as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    (output / 'evaluation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True, help='frozen local task-trained rune_plate weights')
    parser.add_argument('--output', type=Path, required=True, help='new, separate evaluation directory')
    parser.add_argument('--conf', type=float, default=.25)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--padding', type=float, default=.2)
    parser.add_argument('--color', choices=['blue', 'red'], default=None)
    parser.add_argument('--max-previews', type=int, default=6)
    args = parser.parse_args()
    try:
        if args.weights.suffix.lower() == '.onnx':
            from energy_aim.onnx_detector import OnnxProposals
            provider = OnnxProposals(args.weights, classes=('rune_plate',), conf=args.conf,
                                     imgsz=args.imgsz, device=args.device)
            engine = 'onnxruntime'
        else:
            provider = UltralyticsProposals(args.weights, classes=('rune_plate',), conf=args.conf,
                                             imgsz=args.imgsz, device=args.device)
            engine = 'ultralytics'
        # Existing local files are required. Stock COCO class names will be
        # rejected by this adapter on first inference, not accepted as task weights.
        model = dict(weights=str(provider.weights), sha256=_sha256(provider.weights),
                     class_names=['rune_plate'], confidence=args.conf, imgsz=args.imgsz, device=args.device,
                     inference_engine=engine, square_letterbox=True)
        report = evaluate_dataset(args.dataset, args.output, provider, color=args.color,
                                  padding=args.padding, max_previews=args.max_previews,
                                  inference_source='local_task_weights_' + engine, model_info=model)
    except (OSError, ValueError, RuntimeError, ImportError, cv2.error) as exc:
        parser.exit(2, f'Cannot evaluate held-out test: {exc}\n')
    print(json.dumps(dict(output=str(args.output.resolve()), frames=report['frames'],
                          gt_source=LABEL_SOURCE, human_ground_truth=False,
                          proposal_pr=report['proposal_pr_against_projected_reference'],
                          cv_state=report['cv_state_consistency']), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
