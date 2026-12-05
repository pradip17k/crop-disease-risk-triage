"""Rebuild the local healthy-as-early-blight gallery from the archived field run."""
import base64
import hashlib
import io
import json

from PIL import Image, ImageOps
from server import ROOT, SETTINGS, WEB, infer, runtime


def main():
    directory = WEB / 'field-errors'
    directory.mkdir(exist_ok=True)
    records = json.loads((ROOT / 'experiments/source-v2-historical-field/predictions.json').read_text())
    evaluation = json.loads((ROOT / 'models/evaluation.json').read_text())
    bundle = runtime()
    digest = bundle[0]['model_sha256']
    if digest != evaluation['field']['model_sha256']:
        raise ValueError('Select the model used in the archived field evaluation.')
    examples = []
    for row in records:
        if (row['label'], row['predicted']) != ('healthy', 'early_blight'):
            continue
        raw = (ROOT / row['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['sha256']:
            raise ValueError('Historical source photo checksum mismatch.')
        result = infer({'image': base64.b64encode(raw).decode()}, bundle=bundle)
        with Image.open(io.BytesIO(raw)) as source:
            thumbnail = ImageOps.exif_transpose(source).convert('RGB')
            thumbnail.thumbnail((400, 400))
            thumbnail.save(directory / (row['id'] + '.jpg'), quality=86)
        examples.append({**{key: row[key] for key in ('id','label','predicted','confidence','sha256','source_url')},
                         'screening_result': result.get('prediction', 'retake'), 'decision': result['decision']})
    gallery = dict(model_sha256=digest, score_threshold=SETTINGS['score_threshold'], examples=examples)
    (directory / 'examples.json').write_text(json.dumps(gallery, indent=2) + '\n')


if __name__ == '__main__':
    main()
