"""Local-only app server. Optional trained ONNX bundle enables actual inference."""
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import base64, binascii, hashlib, io, json, math, mimetypes, os, platform
from functools import lru_cache
from threading import Lock
from urllib.parse import unquote, urlsplit
from ml.reliability import probabilities, prediction_set, decide
from ml.image_quality import capture_issue
from ml.pair_registry import record_pair
from ml import field_collection
from ml.make_field_splits import present
ROOT = Path(__file__).resolve().parent
WEB = ROOT/'web'
BUNDLE = ROOT/'models'
MAX_BYTES = 7 * 1024 * 1024
MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 20_000_000
MODEL_LOAD_LOCK = Lock()


def scanner_settings(environ):
    try:
        batch_limit = int(environ.get('TRIAGE_MAX_BATCH_FILES', '25'))
        min_score = float(environ.get('TRIAGE_MIN_SCORE', '0.70'))
    except ValueError as error:
        raise ValueError('TRIAGE_MAX_BATCH_FILES must be an integer and TRIAGE_MIN_SCORE a number.') from error
    if batch_limit < 1:
        raise ValueError('TRIAGE_MAX_BATCH_FILES must be positive.')
    if not 0 <= min_score <= 1:
        raise ValueError('TRIAGE_MIN_SCORE must be between 0 and 1.')
    return dict(max_batch_files=batch_limit, score_threshold=min_score, max_file_bytes=MAX_FILE_BYTES)


def inference_threads(environ):
    override = environ.get('TRIAGE_INFERENCE_THREADS')
    if override is not None:
        try:
            threads = int(override)
        except ValueError:
            raise ValueError('TRIAGE_INFERENCE_THREADS must be a positive integer.') from None
        if threads < 1:
            raise ValueError('TRIAGE_INFERENCE_THREADS must be a positive integer.')
        return threads
    available = getattr(os, 'process_cpu_count', os.cpu_count)() or 1
    apple_silicon = platform.system() == 'Darwin' and platform.machine() == 'arm64'
    return min(4 if apple_silicon else 2, available)


SETTINGS = scanner_settings(os.environ)
INFERENCE_THREADS = inference_threads(os.environ)

class ModelUnavailable(RuntimeError):
    """A valid upload can be resubmitted after the local model is available."""


def field_history(bundle, profile):
    """Summarize the matching evaluation once when loading a model bundle."""
    try:
        report = json.loads((bundle/'evaluation.json').read_text())
        field = report['field']
        if (report['available'] is not True or report['version'] != profile['version']
                or field['historical_benchmark_reused'] is not True
                or field['model_sha256'] != profile['model_sha256']):
            return {}
        known = field['known']
        labels = known['class_order']
        matrix = known['confusion_matrix']
        if (labels != profile['classes'] or len(matrix) != len(labels)
                or any(len(row) != len(labels) for row in matrix)
                or any(type(n) is not int or n < 0 for row in matrix for n in row)
                or sum(map(sum, matrix)) != known['count'] or known['count'] <= 0):
            return {}
        healthy = matrix[labels.index('healthy')]
        return {
            label: dict(cohort_size=known['count'], predicted=sum(row[i] for row in matrix),
                        matched=matrix[i][i], healthy_reference=healthy[i],
                        reference_total=sum(matrix[i]))
            for i, label in enumerate(labels)
        }
    except (OSError, ValueError, TypeError, KeyError):
        return {}


@lru_cache(maxsize=1)
def load_runtime(bundle, model_stamp, profile_stamp):
    import onnxruntime as ort
    import numpy
    from PIL import Image
    profile=json.loads((bundle/'profile.json').read_text())
    raw=(bundle/'classifier.onnx').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=profile['model_sha256']:
        raise ValueError('Model and reliability profile do not match.')
    if not isinstance(profile.get('model_name'), str) or not profile['model_name'].strip():
        raise ValueError('Missing model name')
    classes=profile['classes']
    if not classes or len(classes)!=len(set(classes)) or not set(classes)<={'healthy','early_blight','late_blight','septoria'}:
        raise ValueError('Invalid tomato class mapping')
    prediction_set(probabilities([0]*len(classes),profile['temperature']),classes,profile)
    options=ort.SessionOptions();options.intra_op_num_threads=INFERENCE_THREADS
    session=ort.InferenceSession(raw,sess_options=options,providers=['CPUExecutionProvider'])
    if session.get_inputs()[0].name!='images' or session.get_outputs()[0].shape[-1]!=len(classes):
        raise ValueError('Model tensor contract does not match class profile')
    profile['field_history'] = field_history(bundle, profile)
    return profile,session

def runtime():
    # lru_cache alone permits concurrent construction on the first cache miss.
    with MODEL_LOAD_LOCK:
        try:
            model = (BUNDLE/'classifier.onnx').stat()
            profile = (BUNDLE/'profile.json').stat()
            return load_runtime(BUNDLE, (model.st_ino, model.st_ctime_ns, model.st_mtime_ns),
                                (profile.st_ino, profile.st_ctime_ns, profile.st_mtime_ns))
        except Exception as error:
            # ONNX providers have their own exception types, even for invalid files.
            raise ModelUnavailable('The local model could not load. Check its files and dependencies, then resume the batch.') from error

def bundle_status():
    try:
        profile,_=runtime()
        return dict(model_connected=True,model=profile['model_name'],version=profile.get('version','pilot-v1'),crop='Tomato',stage='pilot',field_validated=False,**SETTINGS)
    except ModelUnavailable:
        return dict(model_connected=False,crop='Tomato',stage='implementation',field_validated=False,reason='Trained bundle/dependencies unavailable or incompatible',**SETTINGS)

def model_input(image):
    import numpy as np
    from PIL import Image
    rgb = image if image.mode == 'RGB' else image.convert('RGB')
    resized = rgb.resize((224, 224), Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32) / 255
    return ((pixels - [.485,.456,.406])/[.229,.224,.225]).transpose(2,0,1)[None].astype(np.float32)


DINO_LOCK = Lock()


@lru_cache(maxsize=1)
def dino_runtime():
    from ml.evaluate_dinov2 import OUTPUT, WEIGHTS, WEIGHTS_SHA, digest, load_encoder
    import numpy as np
    report = json.loads((OUTPUT/'comparison.json').read_text())
    head = OUTPUT/'readout.npz'
    if digest(head) != report['head_sha256'] or digest(WEIGHTS) != WEIGHTS_SHA:
        raise ValueError('Unexpected DINOv2 weights')
    with np.load(head) as saved:
        classes = saved['classes'].tolist()
        coef, bias = saved['coef'], saved['bias']
    if classes != report['class_order']:
        raise ValueError('Unexpected DINOv2 classes')
    model, device = load_encoder()
    return model, device, classes, coef, bias


def infer(data, *, bundle=None, record_exposure=False, compare_dino=False):
    try:
        import numpy as np
        from PIL import Image, ImageOps, UnidentifiedImageError
    except ImportError as e:
        raise ModelUnavailable('Install the local inference dependencies, then resume the batch.') from e
    if not isinstance(data, dict) or not isinstance(data.get('image'), str):
        raise ValueError('Select one image file for this request.')
    try:
        raw = base64.b64decode(data['image'], validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError('The uploaded image data could not be read.') from error
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError('Use an image of 5 MiB or less.')
    try:
        with Image.open(io.BytesIO(raw), formats=('JPEG', 'PNG', 'WEBP')) as source:
            if source.width * source.height > MAX_PIXELS:
                raise ValueError('Use an image of 20 megapixels or less.')
            if getattr(source, 'is_animated', False):
                raise ValueError('Select a still photo from the animation.')
            image = ImageOps.exif_transpose(source)
            issue = capture_issue(image)
            if not issue:
                x = model_input(image)
    except Image.DecompressionBombError as error:
        raise ValueError('Use an image of 20 megapixels or less.') from error
    except (UnidentifiedImageError, OSError, SyntaxError) as error:
        raise ValueError('This file could not be read as a JPEG, PNG or WebP photo.') from error
    profile, session = bundle or runtime()
    if issue:
        return dict(mode='quality', model=profile['model_name'], quality_ok=False,
                    decision=dict(action='recapture', reason=issue))
    try:
        result = predict(profile, session, x)
    except Exception as error:
        raise ModelUnavailable('The local model could not finish this prediction. Check the model, then resume the batch.') from error

    if compare_dino:
        try:
            from ml.evaluate_dinov2 import encode_photos
            with DINO_LOCK:
                model, device, classes, coef, bias = dino_runtime()
                ranking = encode_photos(model, [image], device) @ coef + bias
            result['dinov2_label'] = classes[int(ranking.argmax())]
        except Exception as error:
            raise ModelUnavailable('DINOv2 comparison unavailable. Check the optional local model files and training dependencies described in the README.') from error
    history = profile.get('field_history', {}).get(result['label'])
    if history is not None:
        result['historical_field'] = history
    if record_exposure:
        field_collection.record_scored_photo(hashlib.sha256(raw).hexdigest())
    return result


def score_view(profile, session, x):
    logits = session.run(None, {'images': x})[0][0].tolist()
    if len(logits) != len(profile['classes']):
        raise ValueError('Model output does not match class order.')
    scores = probabilities(logits, profile['temperature'])
    return logits, scores, profile['classes'][scores.index(max(scores))]


def predict(profile, session, x):
    import numpy as np
    logits, p, label = score_view(profile, session, x)
    # The calibration profile was fitted to single views. Keep those scores
    # and use transformed views only to detect an unstable top label.
    _, _, mirror_label = score_view(profile, session, x[..., ::-1].copy())
    _, _, rotated_label = score_view(profile, session, np.rot90(x, axes=(-2, -1)).copy())
    labels = profile['classes']
    candidates = prediction_set(p,labels,profile)
    energy = -math.log(sum(math.exp(v-max(logits)) for v in logits))-max(logits)
    # OOD cutoff must come from policy-development data, never an arbitrary constant.
    cutoff = profile.get('energy_cutoff')
    unfamiliar = cutoff is not None and energy > cutoff
    confidence = max(p)
    threshold = SETTINGS['score_threshold']
    if label != mirror_label or label != rotated_label:
        prediction = 'unsure'
        decision = dict(action='expert', reason='The model picked different labels when the photo was mirrored or rotated. Ask an agricultural specialist to verify the leaf.')
    elif confidence < threshold:
        prediction = 'unsure'
        decision = dict(action='expert', reason='The top model score is below the provisional screening threshold. Ask an agricultural specialist to review the leaf.')
    else:
        prediction = label
        decision = decide(label, confidence, candidates, profile, unfamiliar=unfamiliar)
    return dict(mode='model',model=profile['model_name'],quality_ok=True,label=label,confidence=confidence,candidates=candidates,
                prediction=prediction, score_threshold=threshold, mirror_label=mirror_label, rotated_label=rotated_label,
                probabilities=dict(zip(labels,p)),energy=energy,unknown_check_available=cutoff is not None,
                alpha=profile['alpha'],decision=decision,independently_evaluated=profile.get('independently_evaluated',False))

def compare_backgrounds(data):
    if not isinstance(data, dict) or data.get('verified') is not True:
        raise ValueError('Confirm the capture conditions and independent healthy label.')
    record = {}
    for key in ('plant_id', 'session_id', 'leaf_id', 'label_evidence'):
        value = data.get(key)
        if not isinstance(value, str) or not present(value) or len(value) > 500:
            raise ValueError('Enter a valid ' + key.replace('_', ' ') + '.')
        record[key] = value.strip()
    hashes = {}
    for view in ('natural', 'plain'):
        encoded = data.get(view)
        if not isinstance(encoded, str):
            raise ValueError('Supply both photos.')
        raw = base64.b64decode(encoded, validate=True)
        if not raw or len(raw) > MAX_FILE_BYTES:
            raise ValueError('Choose two photos of up to 5 MiB each.')
        hashes[view] = hashlib.sha256(raw).hexdigest()
    if hashes['natural'] == hashes['plain']:
        raise ValueError('Choose two distinct photos of the same leaf.')
    field_collection.require_fresh(hashes.values())
    bundle = runtime()
    record['model_sha256'] = bundle[0]['model_sha256']
    for view, digest in hashes.items():
        result = infer({'image': data[view]}, bundle=bundle)
        if result['mode'] == 'quality':
            raise ValueError(view.capitalize() + ' background. ' + result['decision']['reason'])
        record[view] = dict(result, sha256=digest)
    record_pair(record)
    return record


class Handler(BaseHTTPRequestHandler):
    def send_json(self, data, code=200):
        raw=json.dumps(data,allow_nan=False).encode();self.send_response(code)
        self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(raw)
    def do_GET(self):
        route=urlsplit(self.path).path
        if route == '/api/collection':
            self.send_json(field_collection.inventory())
            return
        if route.startswith('/api/collection/photo/'):
            try:
                raw, mime = field_collection.photo(route.rsplit('/',1)[-1])
            except ValueError:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(raw)
            return
        if route == '/api/status':
            self.send_json(bundle_status());return
        if route == '/api/evaluation/dinov2':
            comparison = ROOT / 'experiments/dinov2-small-ridge/comparison.json'
            try:
                self.send_json(json.loads(comparison.read_text()))
            except (OSError, ValueError):
                self.send_json(dict(available=False), 503)
            return
        if route == '/api/evaluation':
            report=BUNDLE/'evaluation.json'
            self.send_json(json.loads(report.read_text()) if report.exists() else dict(available=False));return
        file=(WEB/unquote(route).lstrip('/')).resolve() if route != '/' else WEB/'index.html'
        if not file.is_relative_to(WEB) or not file.is_file():
            self.send_error(404);return
        self.send_response(200);self.send_header('Content-Type',mimetypes.guess_type(file)[0] or 'application/octet-stream');self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(file.read_bytes())
    def do_POST(self):
        collection = {'/api/collection/add':field_collection.collect, '/api/collection/review':field_collection.review}
        reveal = self.path == '/api/collection/reveal'
        if self.path not in collection and not reveal and self.path not in ('/api/analyze', '/api/compare-models', '/api/compare-backgrounds'):
            self.send_error(404)
            return
        paired = self.path == '/api/compare-backgrounds'
        if self.path != '/api/analyze' and self.headers.get_content_type() != 'application/json':
            self.send_error(415)
            return
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0 < size <= MAX_BYTES * (2 if paired else 1): raise ValueError('Invalid upload size')
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError('Expected a JSON object.')
            if self.path in collection:
                result = collection[self.path](data)
            elif reveal:
                raw, _ = field_collection.photo(field_collection.field(data, 'id'), require_review=True)
                result = infer({'image':base64.b64encode(raw).decode()}, record_exposure=True)
            else:
                result = compare_backgrounds(data) if paired else infer(data, record_exposure=True, compare_dino=self.path == '/api/compare-models')
            status = 200
        except ValueError as error:
            result, status = dict(error=str(error), retryable=False), 400
        except ModelUnavailable as error:
            result, status = dict(error=str(error), retryable=True), 503
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception:
            result, status = dict(error='The local server could not finish this request.', retryable=True), 500
        try:
            self.send_json(result, status)
        except (BrokenPipeError, ConnectionResetError):
            # The browser may have timed out while the local model was running.
            return
if __name__ == '__main__':
    print('Crop Disease Risk Triage: http://127.0.0.1:4180',flush=True)
    ThreadingHTTPServer(('127.0.0.1',4180),Handler).serve_forever()
