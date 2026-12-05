"""Replay the scanner's provisional orientation check on exposed cohorts only."""
import csv
import json
from collections import Counter

from ml.review_candidates import read_photo
from server import ROOT, SETTINGS, model_input, predict, runtime


def replay(rows, root, profile, session):
    counts = Counter()
    for row in rows:
        result = predict(profile, session, model_input(read_photo(row, root)))
        wrong = result['label'] != row['label']
        low = result['confidence'] < result['score_threshold']
        unsure = result['prediction'] == 'unsure'
        for key in ('label', 'prediction'):
            healthy = row['label'] == 'healthy'
            counts[key + '_healthy_as_disease'] += healthy and result[key] not in ('healthy', 'unsure')
            counts[key + '_disease_as_healthy'] += not healthy and result[key] == 'healthy'
        counts['photos'] += 1
        counts['top_label_errors'] += wrong
        counts['unsure_score_only'] += low
        counts['unsure_with_orientation'] += unsure
        counts['newly_flagged_errors'] += unsure and not low and wrong
        counts['newly_flagged_correct'] += unsure and not low and not wrong
        counts['errors_still_above_threshold_with_agreement'] += wrong and not unsure
        if row['label'] == 'healthy':
            counts['healthy_count'] += 1
            counts['healthy_top_label_correct'] += not wrong
            counts['healthy_unsure'] += unsure
    return counts


def main():
    profile, session = runtime()
    with (ROOT / 'data/source-v2-training.csv').open(newline='') as stream:
        validation = [row for row in csv.DictReader(stream) if row['role'] == 'validation']
    records = json.loads((ROOT / 'experiments/source-v2-historical-field/predictions.json').read_text())
    field = [row for row in records if row['label'] != 'unknown']
    print(json.dumps({
        'scope': 'Model-only exploratory replay, before camera quality checks. Historical field data reused.',
        'model_sha256': profile['model_sha256'],
        'score_threshold': SETTINGS['score_threshold'],
        'controlled_validation': replay(validation, ROOT / 'data', profile, session),
        'historical_field': replay(field, ROOT, profile, session)
    }, indent=2))


if __name__ == '__main__':
    main()
