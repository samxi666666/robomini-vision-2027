"""Evaluation accounting on injected proposals, never a real YOLO benchmark."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np

from energy_aim.detector import Detection
from energy_aim.hybrid_detector import Proposal

TOOL = Path(__file__).resolve().parents[1] / 'tools/evaluate_hybrid.py'
SPEC = importlib.util.spec_from_file_location('evaluate_hybrid_under_test', TOOL)
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


def reference(box=(110., 70., 210., 170.), raw='pending'):
    return dict(class_name='rune_plate', plate_id=0, pixel_xyxy=list(box), state_raw=raw)


def sample_image():
    frame = np.zeros((240, 320, 3), np.uint8)
    for p1, p2 in [((126, 118), (140, 123)), ((180, 118), (194, 123)),
                   ((158, 86), (163, 100)), ((158, 140), (163, 154))]:
        cv2.rectangle(frame, p1, p2, (255, 0, 0), -1)
    return frame


def make_dataset(root, accepted=True, review=True):
    entries = []
    image = sample_image()
    if accepted:
        path = root / 'images/test/heldout__000.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), image)
        label = root / 'labels/test/heldout__000.txt'
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text('0 0.5 0.5 0.3125 0.4166666667\n')
        entries.append(dict(session='heldout', split='test', color='blue', width=320, height=240,
                            output_image='images/test/heldout__000.png',
                            output_label='labels/test/heldout__000.txt',
                            status=evaluation.LABEL_SOURCE, human_ground_truth=False,
                            background_attested=False, reasons=[],
                            candidate_boxes=[dict(class_id=0, class_name='rune_plate', plate_id=0,
                                                  state_hint='pending', pixel_xyxy=[110, 70, 210, 170])]))
    if review:
        path = root / 'review/images/test/heldout__001.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), image)
        entries.append(dict(session='heldout', split='test', color='blue', width=320, height=240,
                            output_image='review/images/test/heldout__001.png', output_label=None,
                            status='review', human_ground_truth=False, background_attested=False,
                            reasons=['occluded', 'clipped', 'occluded'],
                            # Deliberately invalid references: the evaluator must
                            # never parse or score a review frame's candidates.
                            candidate_boxes=[dict(pixel_xyxy=['invalid'], state_hint='off')],
                            source_alignment='offline-only telemetry must not enter inference'))
    manifest = dict(label_source=evaluation.LABEL_SOURCE, human_ground_truth=False, images=entries)
    (root / 'manifest.json').write_text(json.dumps(manifest))
    return manifest


class MatchingTests(unittest.TestCase):
    def test_iou_and_maximum_one_to_one_assignment(self):
        self.assertEqual(evaluation.box_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.)
        self.assertEqual(evaluation.box_iou([0, 0, 1, 1], [2, 2, 3, 3]), 0.)
        quality = np.array([[.9, .8], [.7, .4]])
        # Greedily taking the best pair loses one possible match. The specified
        # maximum-cardinality operating-point match must count both objects.
        self.assertEqual(evaluation.one_to_one_matching(quality, quality >= .5), [(0, 1), (1, 0)])

    def test_duplicate_proposal_cannot_claim_same_reference_twice(self):
        proposals = [Proposal((110, 70, 210, 170), .9, 'rune_plate'),
                     Proposal((110, 70, 210, 170), .8, 'rune_plate')]
        metrics = evaluation.proposal_metrics(proposals, [reference()])
        self.assertEqual((metrics['tp'], metrics['fp'], metrics['fn']), (1, 1, 0))

    def test_correct_center_with_wrong_state_is_not_strict_true_positive(self):
        detection = Detection('activated', np.array([160., 120.]), np.zeros((2, 2)), .99)
        metrics = evaluation.center_state_metrics([detection], [reference(raw='pending')])
        self.assertEqual(metrics['center_tp'], 1)
        self.assertEqual(metrics['state_correct'], 0)
        self.assertEqual((metrics['strict_state_tp'], metrics['strict_state_fp'], metrics['strict_state_fn']),
                         (0, 1, 1))
        self.assertFalse(metrics['matches'][0]['state_correct'])

    def test_raw_active_matches_activated_and_boundary_is_exclusive(self):
        detection = Detection('activated', np.array([160., 120.]), np.zeros((2, 2)), .8)
        metrics = evaluation.center_state_metrics([detection], [reference(raw='active')])
        self.assertEqual(metrics['state_correct'], 1)
        edge = Detection('activated', np.array([210., 120.]), np.zeros((2, 2)), .8)
        metrics = evaluation.center_state_metrics([edge], [reference(raw='active')])
        self.assertEqual((metrics['center_tp'], metrics['center_fp'], metrics['center_fn']), (0, 1, 1))

    def test_preview_balance_hard_review_and_uniform_eligible(self):
        entries = [dict(status=evaluation.LABEL_SOURCE, reasons=[]) for _ in range(8)]
        entries += [dict(status='review', reasons=['one']),
                    dict(status='review', reasons=['one', 'two', 'three']),
                    dict(status='review', reasons=['one', 'two'])]
        selected = evaluation.select_preview_indices(entries, 6)
        self.assertEqual(selected, {0, 3, 7, 8, 9, 10})
        selected = evaluation.select_preview_indices(entries, 4)
        self.assertEqual(selected, {0, 7, 9, 10})


class DatasetEvaluationTests(unittest.TestCase):
    def test_coverage_and_review_diagnostics_never_enter_accuracy(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            dataset = base / 'dataset'
            dataset.mkdir()
            make_dataset(dataset)
            calls = []
            def provider(frame):
                calls.append(frame.shape)
                return [Proposal((110, 70, 210, 170), .9, 'rune_plate')]
            report = evaluation.evaluate_dataset(dataset, base / 'evaluation', provider, max_previews=2)
            self.assertEqual(len(calls), 2)  # One eligible + one unscored diagnostic frame.
            coverage = report['frames']
            self.assertEqual(coverage['test_original_images'], 2)
            self.assertEqual(coverage['metric_eligible'], 1)
            self.assertEqual(coverage['eligible_fraction'], .5)
            self.assertEqual(coverage['excluded_review'], 1)
            self.assertEqual(coverage['inference_processed_total'], 2)
            self.assertEqual(report['review_reason_frame_counts'], {'occluded': 1, 'clipped': 1})
            self.assertEqual(report['proposal_pr_against_projected_reference']['tp'], 1)
            self.assertEqual(report['cv_state_consistency'], dict(correct=1, compared=1, mismatches=0, accuracy=1.))
            self.assertEqual(report['review_inference_diagnostics']['proposal_count_total'], 1)
            self.assertEqual(report['review_inference_diagnostics']['cv_refined_count_total'], 1)
            self.assertFalse(report['review_inference_diagnostics']['accuracy_computed'])
            self.assertEqual(report['preview_groups'], {'review': 1, 'eligible': 1})
            self.assertTrue((base / 'evaluation/contactsheet.jpg').is_file())
            records = [json.loads(line) for line in (base / 'evaluation/frames.jsonl').read_text().splitlines()]
            for row in records:
                self.assertEqual(row['gt_source'], 'simulator_projected_approx')
                self.assertFalse(row['human_ground_truth'])
                self.assertIsInstance(row['frontend_wall_ms'], float)
            rejected = next(row for row in records if row['diagnostic_only'])
            self.assertFalse(rejected['evaluation_included'])
            self.assertIsNone(rejected['reference_boxes'])
            self.assertIsNone(rejected['reference_count'])
            self.assertIsNone(rejected['proposal_metrics'])
            self.assertIsNone(rejected['center_state_metrics'])
            self.assertEqual(rejected['cv_refined_count'], 1)
            self.assertNotIn('source_alignment', rejected)

    def test_all_review_still_reports_zero_coverage_without_inventing_accuracy(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            dataset = base / 'dataset'
            dataset.mkdir()
            make_dataset(dataset, accepted=False)
            report = evaluation.evaluate_dataset(dataset, base / 'evaluation', lambda frame: [], max_previews=1)
            self.assertEqual(report['frames']['metric_eligible'], 0)
            self.assertEqual(report['frames']['eligible_fraction'], 0.)
            self.assertEqual(report['frames']['review_diagnostic_frames'], 1)
            self.assertIsNone(report['proposal_pr_against_projected_reference']['precision'])
            self.assertIsNone(report['proposal_pr_against_projected_reference']['recall'])
            self.assertIsNone(report['cv_state_consistency']['accuracy'])
            self.assertEqual(report['preview_groups'], {'review': 1, 'eligible': 0})

    def test_no_mixed_source_labels_or_cross_session_split_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory)
            manifest = make_dataset(dataset, review=False)
            manifest['images'].append(dict(manifest['images'][0], split='train'))
            (dataset / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'session appears'):
                evaluation.load_test_entries(dataset)
            manifest['images'].pop()
            manifest['label_source'] = 'traditional_detector_pseudo'
            (dataset / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'simulator_projected_approx'):
                evaluation.load_test_entries(dataset)

    def test_invalid_eligible_label_fails_instead_of_scoring_metadata_as_truth(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            dataset = base / 'dataset'
            dataset.mkdir()
            make_dataset(dataset, review=False)
            (dataset / 'labels/test/heldout__000.txt').write_text('0 0.8 0.8 0.1 0.1\n')
            with self.assertRaisesRegex(ValueError, 'differ from projected metadata'):
                evaluation.evaluate_dataset(dataset, base / 'evaluation', lambda frame: [], max_previews=0)

    def test_mixed_severity_reports_degradation_and_excludes_review_per_condition(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            dataset = base / 'dataset'
            dataset.mkdir()
            manifest = make_dataset(dataset)
            templates = manifest['images']
            mixed = []
            for index, severity in enumerate(['original', 'harsh', 'extreme']):
                for template in templates:
                    item = json.loads(json.dumps(template))
                    source = dataset / template['output_image']
                    destination = source.with_name(source.stem + '_' + severity + source.suffix)
                    image = cv2.imread(str(source))
                    image[0, 0] = (index * 10, 0, 0)
                    if severity == 'extreme':
                        # Keep only two lamps: center can be correct while the
                        # expected pending state is classified as activated.
                        image[80:105, 150:170] = 0
                        image[135:160, 150:170] = 0
                    cv2.imwrite(str(destination), image)
                    item['output_image'] = str(destination.relative_to(dataset))
                    item['augmentation_severity'] = severity
                    item['image_origin'] = 'native_gazebo_camera' if severity == 'original' else 'offline_augmented'
                    mixed.append(item)
            manifest['images'] = mixed
            (dataset / 'manifest.json').write_text(json.dumps(manifest))
            def provider(frame):
                return [] if frame[0, 0, 0] == 10 else [Proposal((110, 70, 210, 170), .9, 'rune_plate')]
            report = evaluation.evaluate_dataset(dataset, base / 'evaluation', provider, max_previews=0)
            self.assertEqual(report['image_origin_frame_counts'],
                             {'native_gazebo_camera': 2, 'offline_augmented': 4})
            self.assertEqual(report['frames']['test_original_images'], 2)
            self.assertEqual(report['frames']['offline_augmented_images'], 4)
            self.assertEqual(report['frames']['distinct_original_test_frames'], 2)
            self.assertEqual(report['condition_metadata_missing_frames'], 0)
            for condition in report['by_condition'].values():
                self.assertEqual(condition['frames'],
                                 dict(total=2, metric_eligible=1, eligible_fraction=.5, excluded_review=1))
                self.assertEqual(condition['reference_count'], 1)
                self.assertEqual(condition['review_reason_frame_counts'], {'occluded': 1, 'clipped': 1})
            original = report['by_condition']['original']
            self.assertEqual(original['proposal_pr_against_projected_reference']['recall'], 1.)
            self.assertEqual(original['cv_state_consistency']['accuracy'], 1.)
            harsh = report['by_condition']['harsh']
            self.assertEqual(harsh['proposal_pr_against_projected_reference']['fn'], 1)
            self.assertEqual(harsh['proposal_pr_against_projected_reference']['recall'], 0.)
            extreme = report['by_condition']['extreme']
            self.assertEqual(extreme['cv_center_pr_against_projected_lit_reference']['tp'], 1)
            self.assertEqual(extreme['cv_state_consistency']['correct'], 0)
            self.assertEqual(extreme['cv_state_consistency']['accuracy'], 0.)
            self.assertEqual(extreme['cv_center_and_state_pr']['tp'], 0)
            records = [json.loads(line) for line in (base / 'evaluation/frames.jsonl').read_text().splitlines()]
            self.assertEqual(len(records), 6)
            for row in records:
                self.assertIn(row['augmentation_severity'], ['original', 'harsh', 'extreme'])
                self.assertEqual(row['image_origin'], 'native_gazebo_camera'
                                 if row['augmentation_severity'] == 'original' else 'offline_augmented')


if __name__ == '__main__':
    unittest.main()
