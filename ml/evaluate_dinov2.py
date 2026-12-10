"""Fit a frozen DINOv2 linear probe and compare it with archived source-v2 outputs."""
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms

from ml.audit_manifest import audit
from ml.evaluate_centroids import unit_vectors
from ml.review_candidates import read_photo
from server import ROOT

CACHE = ROOT / 'data/torch-cache'
REPO = CACHE / 'dinov2-source'
REVISION = '7764ea0f912e53c92e82eb78a2a1631e92725fc8'
WEIGHTS = CACHE / 'checkpoints/dinov2_vits14_pretrain.pth'
WEIGHTS_SHA = 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
OUTPUT = ROOT / 'experiments/dinov2-small-ridge'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def encode_photos(model, photos, device):
    transform = transforms.Compose([
        transforms.Resize((336, 336)), transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225])
    ])
    inputs = torch.stack([transform(photo.convert('RGB')) for photo in photos])
    tokens = model.forward_features(inputs.to(device))
    cls = unit_vectors(tokens['x_norm_clstoken'].cpu().numpy())
    patches = unit_vectors(tokens['x_norm_patchtokens'].mean(dim=1).cpu().numpy())
    return np.concatenate((cls, patches), axis=1).astype(np.float64)


def features(model, rows, root, device):
    batches = []
    for start in range(0, len(rows), 8):
        photos = [read_photo(row, root) for row in rows[start:start + 8]]
        batches.append(encode_photos(model, photos, device))
    return np.concatenate(batches)


def ridge(x, y, strength):
    # Each class contributes the same total weight. The intercept is unpenalized.
    weight = len(x) / (y.shape[1] * y.sum(axis=0)[y.argmax(axis=1)])
    mean_x = np.average(x, axis=0, weights=weight)
    mean_y = np.average(y, axis=0, weights=weight)
    centered = (x - mean_x) * np.sqrt(weight[:, None])
    targets = (y - mean_y) * np.sqrt(weight[:, None])
    coef = centered.T @ np.linalg.solve(centered @ centered.T + strength * np.eye(len(x)), targets)
    return coef, mean_y - mean_x @ coef


def metrics(truth, predicted, classes):
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    np.add.at(matrix, (truth, predicted), 1)
    hits = matrix.diagonal()
    healthy = classes.index('healthy')
    return dict(correct=int(hits.sum()), count=int(matrix.sum()), confusion_matrix=matrix.tolist(),
                recall=dict(zip(classes, (hits / matrix.sum(axis=1)).tolist())),
                macro_f1=float(np.mean(2 * hits / (matrix.sum(axis=1) + matrix.sum(axis=0)))),
                diseased_called_healthy=int(matrix[:, healthy].sum() - hits[healthy]))


def load_encoder():
    torch.set_num_threads(4)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = torch.hub.load(str(REPO), 'dinov2_vits14', source='local', pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS, map_location='cpu', weights_only=True))
    model.eval().to(device)
    return model, device


def run():
    config = json.loads((ROOT / 'experiments/source-v2/config.json').read_text())
    classes = config['classes']
    manifest = ROOT / 'data/source-v2-training.csv'
    if digest(manifest) != config['manifest_sha256'] or digest(WEIGHTS) != WEIGHTS_SHA:
        raise ValueError('Unexpected manifest or encoder weights')
    revision = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != REVISION:
        raise ValueError('Unexpected DINOv2 revision')
    with manifest.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    root = ROOT / 'data'
    audit_result = audit(rows, root)
    if not audit_result['passes']:
        raise ValueError(audit_result['errors'])
    train = [r for r in rows if r['role'] == 'train']
    validation = [r for r in rows if r['role'] == 'validation']
    test = [r for r in rows if r['role'] == 'test']
    model, device = load_encoder()
    def targets(records):
        return np.array([classes.index(r['label']) for r in records])
    x = features(model, train, root, device)
    y = np.eye(len(classes))[targets(train)]
    vx = features(model, validation, root, device)
    fits = []
    for strength in (.1, 1., 10.):
        coef, bias = ridge(x, y, strength)
        result = metrics(targets(validation), (vx @ coef + bias).argmax(axis=1), classes)
        fits.append((result['macro_f1'], strength, coef, bias, result))
    _, strength, coef, bias, valid = max(fits, key=lambda f: f[:2])
    head = OUTPUT / 'readout.npz'
    np.savez(head, coef=coef, bias=bias, classes=classes)
    with np.load(head) as saved:
        coef, bias = saved['coef'], saved['bias']
    print('Frozen probe. Validation:', valid, flush=True)
    prior = ROOT / 'experiments/source-v2-historical-field'
    field_info = json.loads((prior / 'evaluation.json').read_text())
    if field_info['model_sha256'] != digest(ROOT / 'models/classifier.onnx') or field_info['known']['class_order'] != classes:
        raise ValueError('Historical baseline mismatch')
    field = [r for r in json.loads((prior / 'predictions.json').read_text()) if r['label'] in classes]
    if {r['sha256'] for r in train + validation} & {r['sha256'] for r in field}:
        raise ValueError('Field evaluation overlaps the fitting or selection data')
    predicted = (features(model, field, ROOT, device) @ coef + bias).argmax(axis=1)
    controlled = (features(model, test, root, device) @ coef + bias).argmax(axis=1)
    report = dict(class_order=classes, device=device, validation=valid, train_count=len(train),
                  encoder_sha256=WEIGHTS_SHA, encoder_revision=REVISION, head_sha256=digest(head),
                  baseline_sha256=field_info['model_sha256'],
                  source_manifest_sha256=digest(manifest), selected_strength=strength,
                  validation_scores=[dict(strength=f[1], macro_f1=f[0]) for f in fits],
                  historical_field=metrics(targets(field), predicted, classes),
                  historical_baseline=metrics(targets(field), [classes.index(r['predicted']) for r in field], classes),
                  controlled_test=metrics(targets(test), controlled, classes),
                  field_predictions=[dict(id=r['id'], sha256=r['sha256'], reference=r['label'],
                                          baseline=r['predicted'], candidate=classes[i]) for r, i in zip(field, predicted)])
    (OUTPUT / 'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('Historical field:', report['historical_field'], 'Controlled:', report['controlled_test'])


if __name__ == '__main__':
    run()
