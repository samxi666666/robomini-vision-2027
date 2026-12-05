"""Offline augmentation isolation, occlusion bounds and label/split invariants."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np


TOOL = Path(__file__).resolve().parents[1]/'tools'/'augment_harsh_dataset.py'
spec = importlib.util.spec_from_file_location('harsh_augment', TOOL)
aug = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aug)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class HarshAugmentationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.source = self.root/'projected'
        self.source.mkdir()
        entries, sessions = [], []
        for index, split in enumerate(('train', 'val', 'test')):
            session = 'session_'+split
            sessions.append(dict(name=session, split=split, color='blue', image_count=2))
            for review in (False, True):
                y, x = np.mgrid[:120, :160]
                frame = np.stack([(x*2+index*5)%256, (y*2+20)%256, (x+y+index*10)%256], axis=-1).astype(np.uint8)
                cv2.rectangle(frame, (40, 30), (99, 89), (255, 60, 0), 3)
                image = Path('review/images' if review else 'images')/split/(session+('_review' if review else '')+'.jpg')
                label = None if review else Path('labels')/split/(session+'.txt')
                (self.source/image).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(self.source/image), frame, [cv2.IMWRITE_JPEG_QUALITY, 96])
                box = dict(class_id=0, class_name='rune_plate', state_hint='pending', plate_id=2,
                           pixel_xyxy=[40, 30, 100, 90], yolo_xywh=[.4375, .5, .375, .5],
                           projected_center_world_m=[.1, -.128, .9])
                if label:
                    (self.source/label).parent.mkdir(parents=True, exist_ok=True)
                    (self.source/label).write_bytes(b'0 0.43750000 0.50000000 0.37500000 0.50000000\n')
                entries.append(dict(source='native_vm/'+image.name, source_sha256=digest(self.source/image),
                                    session=session, split=split, color='blue', width=160, height=120,
                                    status='review' if review else aug.LABEL_SOURCE,
                                    label_status=aug.LABEL_SOURCE, human_ground_truth=False,
                                    background_attested=False, hard_negative=False,
                                    reasons=['cropped'] if review else [],
                                    output_image=str(image), output_label=str(label) if label else None,
                                    candidate_boxes=[box], source_alignment=dict(actual_target_states=['off','off','pending','off','off']),
                                    K=[[100,0,80],[0,100,60],[0,0,1]]))
        self.manifest = dict(schema_version=1, source='native_vm/capture', output=str(self.source),
                             label_source=aug.LABEL_SOURCE, human_ground_truth=False,
                             training_ready=False, manual_review_required=True, class_names={'0':'rune_plate'},
                             sessions=sessions, split_policy='Whole sessions only', parameters={'circle_samples':64},
                             limitations=['Approximate labels'], images=entries)
        self.save_manifest()
        (self.source/'dataset.yaml').write_text('path: '+str(self.source)+'\n')

    def tearDown(self):
        self.temporary.cleanup()

    def save_manifest(self):
        (self.source/'manifest.json').write_text(json.dumps(self.manifest))

    def test_deterministic_noise_glare_blur_and_cumulative_occlusion_bound(self):
        frame = np.full((120, 160, 3), 100, np.uint8)
        before = frame.copy()
        boxes = [[0, 0, 160, 120], [15.2, 18.3, 119.8, 99.6], [70, 40, 95, 70]]
        for severity in ('harsh', 'extreme'):
            first, params = aug.augment_image(frame, boxes, 456, severity)
            repeat, again = aug.augment_image(frame, boxes, 456, severity)
            other, _ = aug.augment_image(frame, boxes, 457, severity)
            np.testing.assert_array_equal(first, repeat)
            self.assertEqual(params, again)
            self.assertFalse(np.array_equal(first, other))
            self.assertEqual(first.shape, frame.shape)
            self.assertEqual(first.dtype, np.uint8)
            self.assertFalse(params['geometry_changed'])
            self.assertTrue(params['K_unchanged'])
            mask = np.zeros(frame.shape[:2], np.uint8)
            self.assertTrue(params['occluders'])
            for rectangle in params['occluders']:
                x0, y0, x1, y1 = rectangle['pixel_xyxy']
                mask[y0:y1, x0:x1] = 1
            measured = [aug.box_occlusion_fraction(mask, box) for box in boxes]
            np.testing.assert_allclose(measured, params['additional_occlusion_fraction_per_box'])
            self.assertTrue(all(v <= .4+1e-12 for v in measured))
            self.assertEqual(int(mask.sum()), params['occlusion_mask_pixels'])
        np.testing.assert_array_equal(frame, before)

    def test_dataset_preserves_labels_state_camera_sessions_and_review_status(self):
        before = {str(p.relative_to(self.source)): digest(p) for p in self.source.rglob('*') if p.is_file()}
        output = self.root/'mixed'
        result = aug.augment_dataset(self.source, output, variants=2, seed=20261203, severity='mixed')
        self.assertEqual(len(result['images']), 18)
        self.assertEqual(result['source'], str(self.source))
        self.assertEqual(result['output'], str(output))
        self.assertEqual(result['label_source'], aug.LABEL_SOURCE)
        self.assertEqual(result['schema_version'], self.manifest['schema_version'])
        self.assertEqual(result['sessions'], self.manifest['sessions'])
        self.assertIn(str(output), (output/'dataset.yaml').read_text())
        self.assertEqual((output/'upstream_manifest.json').read_bytes(), (self.source/'manifest.json').read_bytes())
        self.assertEqual(result['source_manifest_sha256'], digest(self.source/'manifest.json'))
        session_splits, paths, conditions = {}, set(), []
        for entry in result['images']:
            index = entry['provenance']['source_manifest_image_index']
            source = self.manifest['images'][index]
            self.assertEqual(entry['candidate_boxes'], source['candidate_boxes'])
            self.assertEqual(entry['source_alignment'], source['source_alignment'])
            self.assertEqual(entry['K'], source['K'])
            self.assertEqual(entry['status'], source['status'])
            self.assertEqual(entry['session'], source['session'])
            self.assertEqual(entry['split'], source['split'])
            session_splits.setdefault(entry['session'], set()).add(entry['split'])
            self.assertNotIn(entry['output_image'], paths)
            paths.add(entry['output_image'])
            image = output/entry['output_image']
            self.assertEqual(entry['source'], str(image))
            self.assertEqual(entry['source_sha256'], digest(image))
            self.assertEqual(entry['upstream_source_sha256'], digest(self.source/source['output_image']))
            self.assertEqual(cv2.imread(str(image)).shape[:2], (120, 160))
            conditions.append(entry['augmentation_severity'])
            if entry['augmentation']['enabled']:
                self.assertEqual(entry['image_origin'], 'offline_augmented')
                self.assertEqual(entry['augmentation']['jpeg_quality'], 92)
                self.assertEqual(entry['augmentation']['severity'], entry['augmentation_severity'])
                self.assertTrue(all(v <= .4+1e-12 for v in entry['augmentation']['additional_occlusion_fraction_per_box']))
            else:
                self.assertEqual(entry['image_origin'], 'native_gazebo_camera')
                self.assertEqual(image.read_bytes(), (self.source/source['output_image']).read_bytes())
            if entry['status'] == 'review':
                self.assertIsNone(entry['output_label'])
                self.assertFalse((output/'labels'/entry['split']/(image.stem+'.txt')).exists())
            else:
                self.assertEqual((output/entry['output_label']).read_bytes(),
                                 (self.source/source['output_label']).read_bytes())
        self.assertTrue(all(len(splits) == 1 for splits in session_splits.values()))
        self.assertEqual(conditions.count('original'), 6)
        self.assertEqual(conditions.count('harsh'), 6)
        self.assertEqual(conditions.count('extreme'), 6)
        self.assertEqual(before, {str(p.relative_to(self.source)): digest(p) for p in self.source.rglob('*') if p.is_file()})

    def test_identical_variants_reproduce_across_new_output_directories(self):
        one = aug.augment_dataset(self.source, self.root/'one', 1, 911, 'extreme')
        two = aug.augment_dataset(self.source, self.root/'two', 1, 911, 'extreme')
        for a, b in zip(one['images'], two['images']):
            self.assertEqual(a['augmentation'], b['augmentation'])
            self.assertEqual(a['source_sha256'], b['source_sha256'])

    def test_rejects_source_overwrite_nested_and_nonempty_output(self):
        for output in (self.source, self.source/'inside', self.root):
            with self.assertRaises(ValueError):
                aug.augment_dataset(self.source, output)
        target = self.root/'nonempty'
        target.mkdir()
        (target/'keep.txt').write_text('keep')
        with self.assertRaises(ValueError):
            aug.augment_dataset(self.source, target)
        self.assertEqual((target/'keep.txt').read_text(), 'keep')

    def test_rejects_split_leakage_and_review_training_labels(self):
        self.manifest['images'][2]['session'] = 'session_train'
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, 'multiple splits'):
            aug.augment_dataset(self.source, self.root/'bad_split')
        self.manifest['images'][2]['session'] = 'session_val'
        self.manifest['images'][1]['output_label'] = self.manifest['images'][0]['output_label']
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, 'review frames'):
            aug.augment_dataset(self.source, self.root/'bad_review')

    def test_zero_variants_and_attested_empty_labels_are_retained(self):
        entry = self.manifest['images'][0]
        entry.update(candidate_boxes=[], hard_negative=True, background_attested=True)
        (self.source/entry['output_label']).write_text('')
        self.save_manifest()
        result = aug.augment_dataset(self.source, self.root/'only_original', 0)
        self.assertEqual(len(result['images']), 6)
        self.assertEqual(result['summary']['train']['hard_negative_images'], 1)
        self.assertTrue(all(e['augmentation_severity'] == 'original' for e in result['images']))


if __name__ == '__main__':
    unittest.main()
