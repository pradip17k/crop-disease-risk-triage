import csv,unittest
from pathlib import Path
from ml.make_field_splits import group_reviewed,split,check_splits,LABELS

def row(n,**kw):
    r=dict(id=str(n),path=f'{n}.jpg',sha256=str(n),source='s',source_url='https://example.org',license='test',label=sorted(LABELS)[n%4],domain='natural_background',review_capture_group='scene'+str(n),physical_capture_group='unresolved',plant_id='p'+str(n),session_id='',site_id='',cross_source_group='',grouping_evidence='synthetic plant registry',grouping_review='approved',label_decision='keep',label_evidence='synthetic reference',reviewer='test',review_date='2026-11-07',overlap_review='approved',review_status='pending_capture_provenance')
    r.update(kw);return r

class FieldSplitTests(unittest.TestCase):
    def test_session_and_plant_links_are_transitive(self):
        rows=[row(0,plant_id='a',session_id='one'),row(1,plant_id='b',session_id='one'),row(2,plant_id='b',session_id='two')]
        self.assertEqual(len({r['group'] for r in group_reviewed(rows)}),1)

    def test_same_scene_across_sources_and_hash_aliases(self):
        rows=[row(0),row(1,source='other',review_capture_group='scene0'),row(2,sha256='1')]
        self.assertEqual(len({r['group'] for r in group_reviewed(rows)}),1)

    def test_missing_and_quarantined_review_rejected(self):
        for changes in [dict(plant_id=''),dict(grouping_evidence=''),dict(label_decision='flag'),dict(review_status='quarantine_label_conflict'),dict(overlap_review='pending')]:
            with self.subTest(changes=changes),self.assertRaises(ValueError):group_reviewed([row(0,**changes)])

    def test_six_roles_field_only_and_order_invariance(self):
        rows=[row(i,domain='staged_plain' if i%7==0 else 'natural_background') for i in range(1200)]
        a=split(rows);self.assertEqual(a,split(rows[::-1]));check_splits(a)
        self.assertEqual({r['role'] for r in a},{'train','validation','temperature','conformal','policy','test'})
        self.assertTrue(all(r['domain']=='natural_background' for r in a if r['role']=='test'))
        a[0]['role']='test' if a[0]['role']!='test' else 'train'
        alias=dict(a[0],id='alias',role='validation')
        with self.assertRaises(ValueError):check_splits(a+[alias])

    def test_sparse_and_unachievable_quotas_fail(self):
        with self.assertRaises(ValueError):split([row(0)])
        with self.assertRaisesRegex(ValueError,'quota'):split([row(i) for i in range(1200)],minimums={'test':{'total':9999,'healthy':25}})

    def test_real_pending_candidates_cannot_be_split(self):
        p=Path(__file__).resolve().parents[1]/'data/field-development/review-v1/candidates.csv'
        with p.open() as f:rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),726)
        with self.assertRaises(ValueError):split(rows)
