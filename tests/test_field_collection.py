import base64
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
from ml import field_collection as collection, pair_registry
from ml.make_field_splits import capture_groups, check_splits
from ml.review_candidates import ReviewQueue, read_photo


class CollectionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        for module, key in ((collection, 'DATABASE'), (pair_registry, 'LOG')):
            patcher = patch.object(module, key, self.directory / key)
            patcher.start()
            self.addCleanup(patcher.stop)

    def capture(self, value, plant='P1', session='S1', day='2026-12-06'):
        stream = io.BytesIO()
        Image.new('RGB', (144, 144), (value, 80, 90)).save(stream, format='PNG')
        return collection.collect(dict(crop='Tomato', plant_id=plant, session_id=session, date=day,
                                       image=base64.b64encode(stream.getvalue()).decode()))

    def observe(self, key, label='healthy'):
        return collection.review(dict(id=key, label=label, reviewer='Reviewer A', evidence='Fixture observation'))

    def test_duplicate_and_conflicting_metadata(self):
        first = self.capture(1)
        self.assertTrue(first['added'])
        self.assertEqual(self.capture(1, 'p1', 's1'), dict(id=first['id'], added=False))
        for args in [(1,'p2','s1'), (2,'p1','s1','2026-12-07')]:
            with self.assertRaises(ValueError):
                self.capture(*args)
        self.capture(2, 'p2')
        inv = collection.inventory()
        self.assertEqual((len(inv['photos']), inv['plants'], inv['sessions']), (2,2,1))

    def test_first_review_is_required_and_immutable(self):
        key = self.capture(1)['id']
        with self.assertRaises(ValueError):
            collection.photo(key, require_review=True)
        with self.assertRaises(ValueError):
            collection.review(dict(id=key,label='healthy',reviewer='R',evidence=''))
        self.observe(key, 'uncertain')
        raw, mime = collection.photo(key, require_review=True)
        self.assertEqual(mime, 'image/png')
        self.assertTrue(raw)
        with self.assertRaises(ValueError):
            self.observe(key)
        self.assertEqual(collection.inventory()['photos'][0]['label'], 'uncertain')

    def test_snapshot_and_later_links_to_exposed_groups(self):
        first = self.capture(1)['id']
        self.capture(2, 'P2','S2')
        self.capture(3, 'P3','S3')
        self.observe(first)
        path = self.directory/'captures.csv'
        with patch.object(collection, 'ROOT', self.directory):
            collection.snapshot(path)
            with self.assertRaises(FileExistsError):
                collection.snapshot(path)
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        queue = ReviewQueue(path, self.directory/'review.db', self.directory/'data')
        self.addCleanup(queue.close)
        with self.assertRaisesRegex(ValueError, 'No verified'):
            queue.export(self.directory/'verified.csv')
        self.assertEqual(read_photo(rows[0], self.directory/'data').size, (144,144))
        self.capture(4, 'P1','S2')  # Connect the two groups after the snapshot.
        collection.record_scored_photo(first)
        grouped = capture_groups(rows)
        blocked = pair_registry.exposed_groups(rows, grouped)
        self.assertEqual({r['plant_id'] for r in rows if grouped[r['id']] in blocked}, {'p1','p2'})

    def test_scoring_after_verified_export_blocks_existing_split_and_later_export(self):
        first = self.capture(70)['id']
        second = self.capture(71, 'P2', 'S1')['id']
        for key in (first, second):
            self.observe(key)
        manifest = self.directory/'review.csv'
        with patch.object(collection, 'ROOT', self.directory):
            collection.snapshot(manifest)
        queue = ReviewQueue(manifest, self.directory/'review.sqlite3', self.directory/'data')
        self.addCleanup(queue.close)
        for row in queue.rows:
            queue.save(row['id'], dict(row, grouping_evidence='Fixture plant and visit IDs'), 'keep', True, True)
        output = self.directory/'verified.csv'
        self.assertEqual(queue.export(output), 2)
        with output.open() as f:
            rows = [dict(row, role='test', group=row['review_component']) for row in csv.DictReader(f)]
        check_splits(rows)
        collection.record_scored_photo(first)
        with self.assertRaisesRegex(ValueError, 'exposed group'):
            check_splits(rows)
        with self.assertRaisesRegex(ValueError, 'No verified'):
            queue.export(self.directory/'again.csv')

    def test_legacy_reveal_flag_remains_excluded(self):
        key = self.capture(1)['id']
        with collection.connect() as db:
            db.execute('UPDATE captures SET exposed=1 WHERE id=?', (key,))
        self.assertTrue(collection.inventory()['photos'][0]['group_exposed'])

    def test_coverage_counts_group_once_per_label_and_respects_external_exposure(self):
        self.assertEqual(collection.inventory()['coverage']['groups'], 0)
        first = self.capture(1)['id']
        self.observe(first)
        self.observe(self.capture(2, 'P2', 'S1')['id'])
        self.observe(self.capture(3, 'P2', 'S2')['id'], 'early_blight')
        self.capture(4, 'P4', 'S2')
        self.observe(self.capture(5, 'P5', 'S5')['id'], 'uncertain')
        stats = collection.inventory()['coverage']
        self.assertEqual((stats['groups'], stats['pending'], stats['uncertain']), (2, 1, 1))
        self.assertEqual(stats['by_label']['healthy'], dict(photos=2, unrevealed_groups=1))
        self.assertEqual(stats['by_label']['early_blight']['unrevealed_groups'], 1)
        pair_registry.record_pair(dict(plant_id='p4', session_id='outside',
                                       natural={'sha256':'other'}, plain={'sha256':'another'}))
        data = collection.inventory()
        self.assertEqual(data['coverage']['by_label']['healthy'], dict(photos=2, unrevealed_groups=0))
        self.assertEqual(data['coverage']['exposed_groups'], 1)
        self.assertEqual({p['group_photos'] for p in data['photos'] if p['group_exposed']}, {4})
        collection.record_scored_photo(first)
        self.assertEqual(collection.inventory()['coverage']['exposed_groups'], 1)

    def test_demo_image_and_gallery_preview_rejected(self):
        for path in (collection.ROOT/'web/samples/healthy.jpg', next((collection.ROOT/'web/field-errors').glob('*.jpg'))):
            with self.subTest(path=path), self.assertRaises(ValueError):
                collection.collect(dict(crop='Tomato',plant_id='p',session_id='s',date='2026-12-06',
                                        image=base64.b64encode(path.read_bytes()).decode()))


class GalleryTests(unittest.TestCase):
    def test_gallery_matches_all_archived_healthy_as_early_errors(self):
        root = collection.ROOT
        records = json.loads((root/'experiments/source-v2-historical-field/predictions.json').read_text())
        files = root/'web/field-errors'
        gallery = json.loads((files/'examples.json').read_text())
        expected = {r['id']:r for r in records if (r['label'],r['predicted']) == ('healthy','early_blight')}
        self.assertEqual(gallery['model_sha256'], json.loads((root/'models/evaluation.json').read_text())['field']['model_sha256'])
        self.assertEqual(len(expected), 6)
        self.assertCountEqual([r['id'] for r in gallery['examples']], expected.keys())
        for r in gallery['examples']:
            for key in ('source_url','confidence','sha256','label','predicted'):
                self.assertEqual(r[key],expected[r['id']][key])
            with Image.open(files/(r['id']+'.jpg')) as image:
                image.verify()
            self.assertIn(r['decision']['action'], ('recapture','expert'))
