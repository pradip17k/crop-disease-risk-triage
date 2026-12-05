"""Compare a fixed equal-weight, three-view classifier with the frozen source-v2 baseline."""
import csv
import hashlib
import json
import sys

import numpy as np

from ml.calibrate import run as calibrate
from ml.reliability import metrics, prediction_set, probabilities
from ml.review_candidates import read_photo
from server import ROOT, model_input, runtime, score_view


def compare_views(row, root, profile, session):
    x = model_input(read_photo(row, root))
    views = (x, x[..., ::-1].copy(), np.rot90(x, axes=(-2, -1)).copy())
    logits = [score_view(profile, session, view)[0] for view in views]
    return dict(row, logits=logits[0]), dict(row, logits=np.mean(logits, axis=0).tolist())


def summarize(rows, profile):
    classes = profile['classes']
    result = metrics(rows, classes, profile['temperature'])
    correct = sum(result['confusion_matrix'][i][i] for i in range(len(classes)))
    covered = 0
    for row in rows:
        p = probabilities(row['logits'], profile['temperature'])
        covered += row['label'] in prediction_set(p, classes, profile)
    return {key: result[key] for key in ('count', 'accuracy', 'macro_f1', 'nll', 'class_order', 'confusion_matrix')} | {
        'correct': correct, 'in_prediction_set': covered,
        'recall_counts': {label: [matrix_row[i], sum(matrix_row)]
                          for i, (label, matrix_row) in enumerate(zip(classes, result['confusion_matrix']))}
    }


def comparison(pairs, baseline, candidate):
    originals, combined = zip(*pairs)
    changes = []
    for first, second in pairs:
        labels = baseline['classes']
        before, after = [labels[int(np.argmax(row['logits']))] for row in (first, second)]
        if before != after:
            changes.append(dict(id=first['id'], reference=first['label'], original=before, combined=after))
    return dict(original=summarize(originals, baseline), combined=summarize(combined, candidate),
                changed_predictions=changes)


def main():
    profile, session = runtime()
    manifest = ROOT / 'data/source-v2-training.csv'
    with manifest.open(newline='') as stream:
        source = list(csv.DictReader(stream))
    prior = ROOT / 'experiments/source-v2-historical-field'
    identity = json.loads((prior / 'evaluation.json').read_text())
    if identity['model_sha256'] != profile['model_sha256'] or identity['known']['class_order'] != profile['classes']:
        raise ValueError('Reference model or class order changed.')
    pairs = {role: [compare_views(row, ROOT / 'data', profile, session)
                    for row in source if row['role'] == role] for role in ('temperature', 'conformal', 'test')}
    calibration_input = dict(classes=profile['classes'], model_sha256=profile['model_sha256'])
    calibration_input.update({role + '_rows': [combined for _, combined in records] for role, records in pairs.items()})
    candidate, _ = calibrate(calibration_input, profile['method'], profile['alpha'])
    field_path = prior / 'predictions.json'
    known = [row for row in json.loads(field_path.read_text()) if row['label'] != 'unknown']
    field_pairs = [compare_views(row, ROOT, profile, session) for row in known]
    for (original, _), saved in zip(field_pairs, known):
        if not np.allclose(original['logits'], saved['logits'], atol=1e-4):
            raise ValueError('Current inference differs from saved field baseline.')
    result = dict(method='Mean logits of original, horizontal reflection, and 90-degree counterclockwise rotation.',
                  scope='Retrospective model-only evaluation before scanner quality and unsure decisions.',
                  model_sha256=profile['model_sha256'], source_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                  field_records_sha256=hashlib.sha256(field_path.read_bytes()).hexdigest(),
                  candidate_temperature=candidate['temperature'], candidate_qhat=candidate['qhat'],
                  calibration_counts={k: len(pairs[k]) for k in ('temperature', 'conformal')},
                  controlled_test=comparison(pairs['test'], profile, candidate),
                  historical_field=comparison(field_pairs, profile, candidate))
    json.dump(result, sys.stdout, indent=2, allow_nan=False)
    print()


if __name__ == '__main__':
    main()
