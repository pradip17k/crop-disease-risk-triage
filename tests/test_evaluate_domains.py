import csv
import io
import json
from pathlib import Path
import unittest

from ml.evaluate_domains import BASELINE, evaluate


def rows(text):
    return csv.DictReader(io.StringIO('image_id,domain,true_label,pred_label\n' + text))


class DomainEvaluationTests(unittest.TestCase):
    def test_unsure_remains_in_recall_denominator_and_domains_stay_separate(self):
        report = evaluate(rows('a,controlled,healthy,healthy\nb,field,healthy,unsure\nc,field,healthy,early_blight'))
        field = report['domains']['field']
        self.assertEqual(field['per_class']['healthy'], {'correct': 0, 'support': 2, 'recall': 0})
        self.assertIsNone(field['per_class']['septoria']['recall'])
        self.assertEqual(report['domains']['controlled']['accuracy'], 1)
        self.assertEqual(field['confusion_matrix'][report['actual_rows'].index('healthy')], [1, 0, 0, 0, 1])

    def test_absent_field_cohort_is_unmeasured(self):
        report = evaluate(rows('a,controlled,healthy,healthy'))
        self.assertEqual(report['domains']['field']['count'], 0)
        self.assertIsNone(report['domains']['field']['accuracy'])

    def test_ambiguous_or_non_test_inputs_fail(self):
        for sample in ['', 'a,other,healthy,healthy', 'a,field,healthy,typo',
                       'a,field,healthy,healthy\na,controlled,healthy,healthy']:
            with self.subTest(sample=sample), self.assertRaises(ValueError):
                evaluate(rows(sample))
        with self.assertRaisesRegex(ValueError, 'held-out'):
            evaluate(csv.DictReader(io.StringIO('image_id,domain,true_label,pred_label,role\na,field,healthy,healthy,train')))

    def test_versioned_predictions_reproduce_both_saved_matrices(self):
        root = Path(__file__).resolve().parents[1]
        saved = json.loads((root / 'models/evaluation.json').read_text())
        with BASELINE.open(newline='') as stream:
            report = evaluate(csv.DictReader(stream))
        for domain, baseline in [('controlled', saved['controlled']['after']), ('field', saved['field']['known'])]:
            with self.subTest(domain=domain):
                self.assertEqual(report['actual_rows'], baseline['class_order'])
                self.assertEqual(report['predicted_columns'], baseline['class_order'])
                self.assertEqual(report['domains'][domain]['confusion_matrix'], baseline['confusion_matrix'])
