"""Fit an offline cosine-centroid readout on the frozen source-v2 training partition."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ml.audit_manifest import audit
from ml.review_candidates import read_photo
from server import ROOT, model_input


def unit_vectors(values):
    lengths = np.linalg.norm(values, axis=-1, keepdims=True)
    if not np.isfinite(lengths).all() or np.any(lengths == 0):
        raise ValueError('Invalid feature vector')
    return values / lengths


def train_centroids(features, labels, classes):
    normalized = unit_vectors(np.asarray(features))
    labels = np.asarray(labels)
    if set(labels) != set(classes):
        raise ValueError('Training class mismatch')
    return unit_vectors(np.stack([normalized[labels == c].mean(axis=0) for c in classes]))


def session(graph):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(graph.SerializeToString(), options, providers=['CPUExecutionProvider'])


def evaluate(rows, root, classes, encoder, candidate, centers):
    matrices = {name: np.zeros((len(classes), len(classes)), dtype=int) for name in ('baseline', 'candidate')}
    changes = []
    for row in rows:
        feed = {'images': model_input(read_photo(row, root))}
        logits, features = encoder.run(None, feed)
        if 'logits' in row:
            np.testing.assert_allclose(logits[0], row['logits'], atol=1e-4)
        scores = candidate.run(None, feed)[0]
        np.testing.assert_allclose(scores, features @ centers.T, atol=1e-4, rtol=1e-5)
        before, after = int(logits.argmax()), int(scores.argmax())
        truth = classes.index(row['label'])
        matrices['baseline'][truth, before] += 1
        matrices['candidate'][truth, after] += 1
        if before != after:
            changes.append(dict(id=row['id'], reference=row['label'], baseline=classes[before], candidate=classes[after]))
    result = {}
    for name, m in matrices.items():
        result[name] = dict(count=int(m.sum()), correct=int(m.trace()), confusion_matrix=m.tolist(),
                            macro_f1=float(np.mean(2 * np.diag(m) / (m.sum(axis=0) + m.sum(axis=1)))))
    return dict(**result, disagreements=changes)


def run(output):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    if output.exists():
        raise ValueError('Choose a new experiment folder.')
    manifest = ROOT / 'data/source-v2-training.csv'
    config = json.loads((ROOT / 'experiments/source-v2/config.json').read_text())
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if manifest_sha != config['manifest_sha256']:
        raise ValueError('Source training manifest changed.')
    with manifest.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    root = ROOT / 'data'
    audit_result = audit(rows, root)
    if not audit_result['passes']:
        raise ValueError(audit_result['errors'])
    prior = ROOT / 'experiments/source-v2-historical-field'
    model = (ROOT / 'models/classifier.onnx').read_bytes()
    model_sha = hashlib.sha256(model).hexdigest()
    field_info = json.loads((prior / 'evaluation.json').read_text())
    classes = config['classes']
    if model_sha != field_info['model_sha256'] or classes != field_info['known']['class_order']:
        raise ValueError('Historical comparison requires the matching source-v2 model and class order.')
    graph = onnx.load_from_string(model)
    pooled = next(node.output[0] for node in graph.graph.node if node.name == '/Flatten')
    graph.graph.output.append(helper.make_tensor_value_info(pooled, TensorProto.FLOAT, ['batch', 576]))
    encoder = session(graph)
    train = [r for r in rows if r['role'] == 'train']
    features = [encoder.run([pooled], {'images': model_input(read_photo(r, root))})[0][0] for r in train]
    centers = train_centroids(features, [r['label'] for r in train], classes)
    # Common positive query norm does not affect cosine argmax. Output is a ranking score.
    del graph.graph.output[:]
    graph.graph.initializer.append(numpy_helper.from_array(centers.T.copy(), 'centroid_weights'))
    graph.graph.node.append(helper.make_node('MatMul', [pooled, 'centroid_weights'], ['class_scores']))
    graph.graph.output.append(helper.make_tensor_value_info('class_scores', TensorProto.FLOAT, ['batch', len(classes)]))
    graph = onnx.utils.Extractor(graph).extract_model(['images'], ['class_scores'])
    onnx.checker.check_model(graph)
    candidate = session(graph)
    report = dict(method='Mean unit feature per class, then normalize each mean. Rank by cosine similarity.',
                  class_order=classes, baseline_sha256=model_sha, source_manifest_sha256=manifest_sha,
                  train_counts=dict(Counter(r['label'] for r in train)), scope='Offline original-view top labels before scanner checks.')
    for role in ('validation', 'test'):
        report['controlled_' + role] = evaluate([r for r in rows if r['role'] == role], root, classes, encoder, candidate, centers)
    field = json.loads((prior / 'predictions.json').read_text())
    known = [r for r in field if r['label'] in classes]
    if {r['sha256'] for r in train} & {r['sha256'] for r in known}:
        raise ValueError('Training and field photo overlap.')
    report['historical_field'] = evaluate(known, ROOT, classes, encoder, candidate, centers)
    raw = graph.SerializeToString()
    report['candidate_sha256'] = hashlib.sha256(raw).hexdigest()
    output.mkdir(parents=True)
    (output / 'classifier.onnx').write_bytes(raw)
    (output / 'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
