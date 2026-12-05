"""Local model-only comparison on controlled source-v2 validation photos."""
import csv
from collections import Counter

from PIL import ImageEnhance
from ml.review_candidates import read_photo
from server import ROOT, runtime, model_input


def main():
    profile, session = runtime()
    with (ROOT / 'data/source-v2-training.csv').open(newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['role'] == 'validation']
    print(profile['model_name'], profile['model_sha256'])
    print('Controlled validation only. Brightness variants repeat the same photos.')
    for factor in (1.0, 0.65, 1.35):
        baseline, mirrored, support = Counter(), Counter(), Counter()
        for row in rows:
            photo = read_photo(row, ROOT / 'data')
            x = model_input(ImageEnhance.Brightness(photo).enhance(factor))
            original = session.run(None, {'images': x})[0][0]
            flipped = session.run(None, {'images': x[..., ::-1].copy()})[0][0]
            label = row['label']
            actual = profile['classes'].index(label)
            support[label] += 1
            baseline[label] += int(original.argmax() == actual)
            mirrored[label] += int(((original + flipped) / 2).argmax() == actual)
        print(f'Brightness ×{factor} | correct original / mirror average / total')
        print('all', baseline.total(), mirrored.total(), support.total())
        for label in profile['classes']:
            print(label, baseline[label], mirrored[label], support[label])


if __name__ == '__main__':
    main()
