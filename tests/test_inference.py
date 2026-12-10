"""Optional integration checks against the actual local pilot bundle."""
import unittest,base64,json,hashlib,importlib.util,io,csv
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
import server
AVAILABLE=all(importlib.util.find_spec(m) for m in ['numpy','PIL','onnxruntime']) and (server.BUNDLE/'classifier.onnx').exists()
@unittest.skipUnless(AVAILABLE,'Local trained model and inference dependencies required')
class InferenceTests(unittest.TestCase):
    def test_disagreement_defers_even_high_scores(self):
        import numpy as np
        profile, _ = server.runtime()
        x = np.arange(12).reshape(1, 3, 2, 2)
        for mirror, rotated in [('healthy', 'septoria'), ('septoria', 'healthy')]:
            session = unittest.mock.Mock()
            session.run.side_effect = [
                [np.array([[10 if name == label else 0 for name in profile['classes']]])]
                for label in ('healthy', mirror, rotated)
            ]
            result = server.predict(profile, session, x)
            self.assertEqual(result['prediction'], 'unsure')
            self.assertEqual(result['decision']['action'], 'expert')
            self.assertGreater(result['confidence'], .99)
            self.assertEqual((result['mirror_label'], result['rotated_label']), (mirror, rotated))
            calls = session.run.call_args_list
            np.testing.assert_array_equal(calls[1].args[1]['images'], x[..., ::-1])
            np.testing.assert_array_equal(calls[2].args[1]['images'], np.rot90(x, axes=(-2,-1)))

    def test_bundle_identity_and_real_prediction(self):
        r=server.infer(dict(image=base64.b64encode((server.WEB/'samples/early.jpg').read_bytes()).decode()))
        self.assertEqual(r['mode'],'model');self.assertAlmostEqual(sum(r['probabilities'].values()),1)
        self.assertIn(r['label'],r['probabilities']);self.assertIn(r['decision']['action'],{'expert','recapture'})
        self.assertFalse(r['unknown_check_available'])
        self.assertEqual(r['historical_field'], dict(cohort_size=38, predicted=26,
                         matched=9, healthy_reference=6, reference_total=9))

    def test_field_history_requires_matching_evaluation(self):
        import tempfile
        profile, _ = server.runtime()
        self.assertEqual(profile['field_history']['healthy'], dict(cohort_size=38,
                         predicted=0, matched=0, healthy_reference=0, reference_total=8))
        self.assertEqual(server.field_history(server.BUNDLE, dict(profile, model_sha256='other')), {})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertEqual(server.field_history(root, profile), {})
            report = json.loads((server.BUNDLE/'evaluation.json').read_text())
            report['field']['known']['count'] += 1
            (root/'evaluation.json').write_text(json.dumps(report))
            self.assertEqual(server.field_history(root, profile), {})
    def test_provisional_threshold_preserves_real_scores_and_handles_boundary(self):
        request = dict(image=base64.b64encode((server.WEB/'samples/early.jpg').read_bytes()).decode())
        with patch.dict(server.SETTINGS, score_threshold=1):
            unsure = server.infer(request)
        self.assertEqual(unsure['prediction'], 'unsure')
        self.assertEqual(unsure['decision']['action'], 'expert')
        self.assertEqual(unsure['score_threshold'], 1)
        self.assertGreater(unsure['confidence'], 0)
        with patch.dict(server.SETTINGS, score_threshold=unsure['confidence']):
            at_threshold = server.infer(request)
        self.assertEqual(at_threshold['prediction'], unsure['label'])
        self.assertEqual(at_threshold['probabilities'], unsure['probabilities'])

    def test_concurrent_first_requests_share_one_loaded_model(self):
        import onnxruntime as ort
        server.load_runtime.cache_clear()
        with patch.object(ort, 'InferenceSession', wraps=ort.InferenceSession) as constructor:
            with ThreadPoolExecutor(max_workers=4) as pool:
                sessions = list(pool.map(lambda _: server.runtime()[1], range(4)))
        self.assertEqual(constructor.call_count, 1)
        self.assertTrue(all(session is sessions[0] for session in sessions))

    def test_capture_reasons_precede_inference(self):
        from PIL import Image, ImageFilter
        with Image.open(server.WEB/'samples/early.jpg') as sample:
            blurred = sample.filter(ImageFilter.GaussianBlur(8))
        examples = [
            (Image.new('RGB', (127, 150)), 'resolution'),
            (Image.new('RGB', (256, 256), 'white'), 'bright'),
            (Image.new('RGB', (256, 256), 'black'), 'dark'),
            (blurred, 'blurry'),
        ]
        with patch('server.runtime') as runtime:
            session = unittest.mock.Mock()
            runtime.return_value = ({'model_name': 'quality-test'}, session)
            for image, reason in examples:
                with self.subTest(reason=reason):
                    stream = io.BytesIO()
                    image.save(stream, format='PNG')
                    result = server.infer(dict(image=base64.b64encode(stream.getvalue()).decode()))
                    self.assertEqual(result['mode'], 'quality')
                    self.assertEqual(result['decision']['action'], 'recapture')
                    self.assertIn(reason, result['decision']['reason'])
                    self.assertNotIn('confidence', result)
                    self.assertNotIn('label', result)
            session.run.assert_not_called()

    def test_invalid_and_unsupported_uploads(self):
        from PIL import Image
        stream = io.BytesIO()
        Image.new('RGB', (150, 150)).save(stream, format='GIF')
        cases = [
            ({'image': base64.b64encode(stream.getvalue()).decode()}, 'JPEG, PNG or WebP'),
            ({'image': '%%%bad%%%'}, 'could not be read'),
            ({'image': base64.b64encode(b'x' * (server.MAX_FILE_BYTES + 1)).decode()}, '5 MiB'),
            ({}, 'Select one'),
            ([], 'Select one'),
        ]
        for request, reason in cases:
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ValueError, reason):
                    server.infer(request)

    def test_excessive_pixel_count_rejected_before_decode(self):
        sample = (server.WEB/'samples/early.jpg').read_bytes()
        with patch.object(server, 'MAX_PIXELS', 16384):
            with self.assertRaisesRegex(ValueError, 'megapixels'):
                server.infer(dict(image=base64.b64encode(sample).decode()))

    def test_quality_gate_precedes_classifier(self):
        from PIL import Image
        b=io.BytesIO();Image.new('RGB',(256,256),'black').save(b,format='PNG')
        r=server.infer(dict(image=base64.b64encode(b.getvalue()).decode()))
        self.assertFalse(r['quality_ok']);self.assertEqual(r['decision']['action'],'recapture')
        self.assertNotIn('confidence',r)
    def test_bad_image_is_not_a_prediction(self):
        with self.assertRaises(Exception):server.infer(dict(image=base64.b64encode(b'invalid').decode()))
    def test_model_profile_hash_mismatch_blocks_connection(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'classifier.onnx').write_bytes(b'invalid');(root/'profile.json').write_text(json.dumps(dict(model_sha256='wrong')))
            with patch.object(server,'BUNDLE',root):self.assertFalse(server.bundle_status()['model_connected'])
        server.load_runtime.cache_clear()
    def test_test_cohort_count_matches_published_report(self):
        report=json.loads((server.BUNDLE/'evaluation.json').read_text())
        with (server.ROOT/report.get('manifest_path','data/manifest.csv')).open(newline='') as f:rows=list(csv.DictReader(f))
        self.assertEqual(report['controlled']['after']['count'],sum(r['role']=='test' for r in rows))
        self.assertFalse(report['guidance_enabled']);self.assertEqual(report['field']['model_sha256'],hashlib.sha256((server.BUNDLE/'classifier.onnx').read_bytes()).hexdigest())


class ScannerSettingsTests(unittest.TestCase):
    def test_thread_override_and_platform_defaults(self):
        self.assertEqual(server.inference_threads({'TRIAGE_INFERENCE_THREADS': '3'}), 3)
        for invalid in ('0', '-1', '2.5'):
            with self.assertRaisesRegex(ValueError, 'TRIAGE_INFERENCE_THREADS'):
                server.inference_threads({'TRIAGE_INFERENCE_THREADS': invalid})
        count = 'process_cpu_count' if hasattr(server.os, 'process_cpu_count') else 'cpu_count'
        with patch.object(server.os, count, return_value=8), patch('server.platform.system', return_value='Darwin'):
            with patch('server.platform.machine', return_value='arm64'):
                self.assertEqual(server.inference_threads({}), 4)
            with patch('server.platform.machine', return_value='x86_64'):
                self.assertEqual(server.inference_threads({}), 2)

    def test_defaults_overrides_and_invalid_settings(self):
        self.assertEqual(server.scanner_settings({})['max_batch_files'], 25)
        self.assertEqual(server.scanner_settings({})['score_threshold'], 0.70)
        settings = server.scanner_settings({'TRIAGE_MAX_BATCH_FILES': '7', 'TRIAGE_MIN_SCORE': '0.85'})
        self.assertEqual(settings['max_batch_files'], 7)
        self.assertEqual(settings['score_threshold'], 0.85)
        for key, value in [('TRIAGE_MAX_BATCH_FILES', '0'), ('TRIAGE_MAX_BATCH_FILES', '2.5'),
                           ('TRIAGE_MIN_SCORE', 'nan'), ('TRIAGE_MIN_SCORE', '1.1')]:
            with self.subTest(key=key, value=value):
                with self.assertRaisesRegex(ValueError, key):
                    server.scanner_settings({key: value})
