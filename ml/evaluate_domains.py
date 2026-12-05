"""Report per-class recall and confusion matrices from local held-out predictions."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from ml.make_field_splits import LABELS


BASELINE = Path(__file__).resolve().parents[1] / 'experiments/source-v2-deferral/predictions.csv'
DOMAINS = {'controlled': 'controlled', 'field': 'field', 'historical_field': 'field'}
REQUIRED = {'image_id', 'domain', 'true_label', 'pred_label'}


def evaluate(reader):
    if not REQUIRED.issubset(reader.fieldnames or ()):
        raise ValueError('CSV needs columns ' + ', '.join(sorted(REQUIRED)))
    seen = set()
    counts = {'controlled': Counter(), 'field': Counter()}
    classes = sorted(LABELS)
    has_unsure = False
    for row in reader:
        image_id = (row['image_id'] or '').strip()
        domain = DOMAINS.get(row['domain'])
        actual, predicted = row['true_label'], row['pred_label']
        if not image_id or image_id in seen:
            raise ValueError(f'Missing or repeated image_id at line {reader.line_num}')
        if domain is None or actual not in LABELS or predicted not in LABELS | {'unsure'}:
            raise ValueError(f'Unknown domain or label at line {reader.line_num}')
        if 'role' in row and row['role'] != 'test':
            raise ValueError(f'Expected a held-out test row at line {reader.line_num}')
        seen.add(image_id)
        has_unsure |= predicted == 'unsure'
        counts[domain][actual, predicted] += 1
    if not seen:
        raise ValueError('No held-out predictions in CSV')
    columns = classes + (['unsure'] if has_unsure else [])
    report = {}
    for domain, cells in counts.items():
        matrix = [[cells[actual, predicted] for predicted in columns] for actual in classes]
        per_class = {}
        correct = 0
        for label, row in zip(classes, matrix):
            hits, support = cells[label, label], sum(row)
            correct += hits
            per_class[label] = dict(correct=hits, support=support, recall=hits/support if support else None)
        total = cells.total()
        diseases = LABELS - {'healthy'}
        outcomes = dict(
            healthy_as_disease=sum(cells['healthy', label] for label in diseases),
            disease_as_healthy=sum(cells[label, 'healthy'] for label in diseases),
            unsure=sum(cells[label, 'unsure'] for label in classes),
        )
        report[domain] = dict(**outcomes, count=total, correct=correct, accuracy=correct/total if total else None,
                              per_class=per_class, confusion_matrix=matrix)
    return dict(actual_rows=classes, predicted_columns=columns, domains=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path, nargs='?', default=BASELINE,
                        help='CSV with image_id,domain,true_label,pred_label (default: saved source-v2 predictions)')
    args = parser.parse_args()
    try:
        raw = args.predictions.read_bytes()
        with io.StringIO(raw.decode('utf-8-sig'), newline='') as stream:
            report = evaluate(csv.DictReader(stream))
        report['input_sha256'] = hashlib.sha256(raw).hexdigest()
    except (ValueError, OSError, csv.Error) as error:
        parser.exit(1, f'Evaluation failed: {error}\n')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
