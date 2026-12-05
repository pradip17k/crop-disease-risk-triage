import csv
import hashlib
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from ml.make_field_splits import check_splits, group_reviewed
from ml.review_candidates import ReviewQueue, progress_counts, read_photo


class CandidateReviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / 'source.csv'
        self.database = self.root / 'decisions.db'
        self.output = self.root / 'verified.csv'
        self.rows = []
        for i in range(4):
            path = self.root / f'{i}.png'
            Image.new('RGB', (30, 40), color=(20, 100 + i, 160)).save(path)
            self.rows.append(dict(id=str(i), path=path.name, source='farm' if i < 3 else 'other',
                                  sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                  label='healthy', domain='natural_background', review_status='pending_capture_provenance',
                                  source_url='example', license='test', review_capture_group=f'scene{i}',
                                  physical_capture_group='unresolved', plant_id='', session_id='',
                                  site_id='', cross_source_group='', label_decision='pending', overlap_review='pending',
                                  reviewer='', grouping_review='pending', label_evidence='', grouping_evidence='', review_date=''))
        with self.manifest.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)

    def open(self):
        queue = ReviewQueue(self.manifest, self.database, self.root)
        self.addCleanup(queue.close)
        return queue

    def fields(self, **extra):
        return dict({'reviewer': 'Test reviewer', 'label_evidence': 'Publisher entry verified',
                     'grouping_evidence': 'Field registry entry'}, **extra)

    def test_status_prioritizes_healthy_natural_photos_and_only_reads_saved_decisions(self):
        self.rows[0]['domain'] = 'staged_plain'
        with self.manifest.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        with closing(ReviewQueue(self.manifest, self.database, self.root, read_only=True)) as queue:
            self.assertEqual(queue.rows[0]['id'], '1')
            self.assertEqual(progress_counts(queue.rows)['healthy_natural_background']['pending'], 3)
        self.assertFalse(self.database.exists())
        queue = self.open()
        queue.save('1', self.fields(plant_id='one'), 'keep', True, True)
        queue.save('2', self.fields(), 'drop', False, False)
        with closing(ReviewQueue(self.manifest, self.database, self.root, read_only=True)) as saved:
            self.assertEqual(progress_counts(saved.rows)['all'], dict(verified=1, rejected=1, pending=2))

    def test_export_uses_only_verified_and_keeps_bridge_and_cross_source_groups(self):
        before = self.manifest.read_bytes()
        queue = self.open()
        queue.save('0', self.fields(plant_id='P1'), 'keep', True, True)
        queue.save('1', self.fields(plant_id='P1', session_id='S2'), 'drop', False, False)
        queue.save('2', self.fields(session_id='S2', cross_source_group='global-A'), 'keep', True, True)
        queue.save('3', self.fields(plant_id='x', cross_source_group='global-A'), 'keep', True, True)
        self.assertEqual(queue.export(self.output), 3)
        with self.output.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r['id'] for r in rows], ['0', '2', '3'])
        self.assertEqual(len({r['group'] for r in group_reviewed(rows)}), 1)
        tampered = [dict(r, group=r['id'], role='test' if r['id'] == '0' else 'train') for r in rows]
        with self.assertRaisesRegex(ValueError, 'leakage'):
            check_splits(tampered)
        with self.assertRaises(FileExistsError):
            queue.export(self.output)
        self.assertEqual(self.manifest.read_bytes(), before)

    def test_incomplete_edits_resume_without_qualifying_for_splits(self):
        queue = self.open()
        queue.save('0', self.fields(plant_id='P1'), 'pending', True, False)
        queue.save('1', self.fields(plant_id='P2'), 'keep', True, False)
        resumed = self.open()
        self.assertEqual(resumed.by_id['0']['plant_id'], 'P1')
        self.assertEqual(resumed.by_id['1']['label_decision'], 'keep')
        with self.assertRaisesRegex(ValueError, 'No verified'):
            resumed.export(self.output)
        self.assertFalse(self.output.exists())
        resumed.save('1', self.fields(plant_id='P2'), 'keep', True, True)
        self.assertEqual(resumed.export(self.output), 1)
        with self.assertRaisesRegex(ValueError, 'Another reviewer'):
            queue.save('1', self.fields(plant_id='P1'), 'drop', False, False)

    def test_open_review_exports_latest_decisions_and_bridge_without_overwriting_edits(self):
        writer = self.open()
        writer.save('0', self.fields(plant_id='P1'), 'keep', True, True)
        writer.save('1', self.fields(plant_id='P1'), 'keep', True, True)
        exporter = self.open()
        writer.save('1', self.fields(plant_id='P1', session_id='S2'), 'drop', False, False)
        writer.save('2', self.fields(session_id='S2'), 'keep', True, True)
        self.assertEqual(exporter.export(self.output), 2)
        with self.output.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r['id'] for r in rows], ['0', '2'])
        self.assertEqual(rows[0]['review_component'], rows[1]['review_component'])
        fresh_output = self.root / 'fresh.csv'
        writer.export(fresh_output)
        self.assertEqual(self.output.read_bytes(), fresh_output.read_bytes())
        # Exporting must not silently refresh the version of an unsaved form.
        with self.assertRaisesRegex(ValueError, 'Another reviewer'):
            exporter.save('1', self.fields(plant_id='stale'), 'keep', True, True)

    def test_rejection_during_image_validation_prevents_stale_publication(self):
        writer = self.open()
        writer.save('0', self.fields(plant_id='P1'), 'keep', True, True)
        exporter = self.open()

        def reject_while_reading(row, root):
            image = read_photo(row, root)
            writer.save(row['id'], self.fields(label_evidence='Label cannot be verified'), 'drop', False, False)
            return image

        with patch('ml.review_candidates.read_photo', side_effect=reject_while_reading):
            with self.assertRaisesRegex(ValueError, 'changed during export'):
                exporter.export(self.output)
        self.assertFalse(self.output.exists())
        with self.assertRaisesRegex(ValueError, 'No verified'):
            exporter.export(self.output)

    def test_missing_evidence_and_changed_images_cannot_be_confirmed(self):
        queue = self.open()
        for fields in [self.fields(label_evidence=''), self.fields(), self.fields(plant_id='p', reviewer='')]:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                queue.save('0', fields, 'keep', True, True)
        self.assertEqual(read_photo(self.rows[0], self.root).size, (30, 40))
        (self.root / '0.png').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            queue.save('0', self.fields(plant_id='p'), 'keep', True, True)
        queue.save('0', self.fields(label_evidence='Broken image'), 'drop', False, False)
        with self.assertRaisesRegex(ValueError, 'outside'):
            read_photo(dict(self.rows[0], path='../0.png'), self.root)

    def test_log_refuses_a_different_manifest_version(self):
        self.open()
        self.manifest.write_bytes(self.manifest.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'another manifest version'):
            with closing(ReviewQueue(self.manifest, self.database, self.root)):
                pass


if __name__ == '__main__':
    unittest.main()
