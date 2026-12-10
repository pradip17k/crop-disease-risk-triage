import base64
import hashlib
import io
import sqlite3
from http.client import HTTPConnection
import importlib.util
import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest.mock import Mock, patch

import server
from ml import field_collection, pair_registry


AVAILABLE = all(importlib.util.find_spec(name) for name in ('numpy', 'PIL', 'onnxruntime'))


@unittest.skipUnless(AVAILABLE and (server.BUNDLE / 'classifier.onnx').is_file(), 'Local model required')
class LocalModelRecoveryTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(field_collection, 'DATABASE', directory/'collection.sqlite3'))
        self.enterContext(patch.object(pair_registry, 'LOG', directory/'study.sqlite3'))
        self.image = {'image': base64.b64encode((server.WEB / 'samples/early.jpg').read_bytes()).decode()}
        self.httpd = server.ThreadingHTTPServer(('127.0.0.1', 0), server.Handler)
        thread = Thread(target=self.httpd.serve_forever, kwargs={'poll_interval': 0.02}, daemon=True)
        thread.start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(self.httpd.shutdown)
        self.addCleanup(server.load_runtime.cache_clear)
        self.enterContext(patch.object(server.Handler, 'log_message'))

    def request(self, path, payload=None):
        connection = HTTPConnection(*self.httpd.server_address, timeout=6)
        try:
            if payload is None:
                connection.request('GET', path)
            else:
                connection.request('POST', path, json.dumps(payload), {'Content-Type': 'application/json'})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def test_missing_and_damaged_bundles_can_be_replaced_without_restarting(self):
        real_bundle = server.BUNDLE
        with tempfile.TemporaryDirectory() as folder, patch.object(server, 'BUNDLE', Path(folder)):
            status, result = self.request('/api/analyze', self.image)
            self.assertEqual(status, 503)
            self.assertTrue(result['retryable'])
            self.assertNotIn('confidence', result)

            bad_image = {'image': base64.b64encode(b'invalid photo').decode()}
            status, result = self.request('/api/analyze', bad_image)
            self.assertEqual(status, 400)
            self.assertFalse(result['retryable'])

            model_path = server.BUNDLE / 'classifier.onnx'
            profile_path = server.BUNDLE / 'profile.json'
            model_path.write_bytes(b'invalid test fixture')
            profile = json.loads((real_bundle / 'profile.json').read_bytes())
            profile['model_sha256'] = hashlib.sha256(model_path.read_bytes()).hexdigest()
            profile_path.write_text(json.dumps(profile))
            status, result = self.request('/api/status')
            self.assertEqual(status, 200)
            self.assertFalse(result['model_connected'])
            self.assertEqual(self.request('/api/analyze', self.image)[0], 503)

            model_path.write_bytes((real_bundle / 'classifier.onnx').read_bytes())
            profile_path.write_bytes((real_bundle / 'profile.json').read_bytes())
            self.assertTrue(self.request('/api/status')[1]['model_connected'])
            status, result = self.request('/api/analyze', self.image)
            self.assertEqual(status, 200)
            self.assertEqual(result['mode'], 'model')
            self.assertIn(result['label'], result['probabilities'])

    def test_scanner_before_or_after_collection_exposes_linked_photos(self):
        from PIL import Image
        import numpy as np
        def fixture(seed):
            pixels = np.random.default_rng(seed).integers(0, 256, (180, 180, 3), dtype=np.uint8)
            buf = io.BytesIO()
            Image.fromarray(pixels).save(buf, 'PNG')
            return {'image': base64.b64encode(buf.getvalue()).decode()}

        for seed, prior_scan in [(1, True), (10, False)]:
            with self.subTest(prior_scan=prior_scan):
                data = fixture(seed)
                def scan():
                    status, result = self.request('/api/analyze', data)
                    self.assertEqual((status, result['mode']), (200, 'model'))
                if prior_scan:
                    scan()
                session = 'visit-' + str(seed)
                for offset, photo in enumerate((data, fixture(seed+1))):
                    status, result = self.request('/api/collection/add', dict(photo, crop='Tomato',
                        plant_id=f'plant-{seed}-{offset}', session_id=session, date='2026-12-06'))
                    self.assertEqual(status, 200, result)
                scan()
                inventory = self.request('/api/collection')[1]
                linked = [p for p in inventory['photos'] if p['session_id'] == session]
                self.assertEqual(len(linked), 2)
                self.assertTrue(all(p['group_exposed'] for p in linked))
        with field_collection.connect() as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM scored_photos').fetchone()[0], 2)
            self.assertEqual([c['name'] for c in db.execute('PRAGMA table_info(scored_photos)')], ['sha256'])

    def test_quality_only_and_failed_reveal_leave_group_unexposed(self):
        from PIL import Image
        buf = io.BytesIO()
        Image.new('RGB', (180, 180), 'black').save(buf, 'PNG')
        data = {'image': base64.b64encode(buf.getvalue()).decode()}
        status, saved = self.request('/api/collection/add', dict(data, crop='Tomato',
            plant_id='test-plant', session_id='test-visit', date='2026-12-06'))
        self.assertEqual(status, 200)
        key = {'id': saved['id']}
        self.assertEqual(self.request('/api/collection/reveal', key)[0], 400)
        self.assertEqual(self.request('/api/collection/review', dict(key, label='uncertain',
                                     reviewer='test', evidence='test'))[0], 200)
        for path, body in [('/api/analyze', data), ('/api/collection/reveal', key)]:
            status, result = self.request(path, body)
            self.assertEqual((status, result['mode']), (200, 'quality'))
        self.assertFalse(self.request('/api/collection')[1]['photos'][0]['group_exposed'])

    def test_log_failure_withholds_model_result(self):
        with patch.object(field_collection, 'record_scored_photo', side_effect=sqlite3.OperationalError('read only')):
            status, result = self.request('/api/analyze', self.image)
        self.assertEqual(status, 500)
        self.assertTrue(result['retryable'])
        self.assertNotIn('prediction', result)

    def test_runtime_failure_is_retryable_and_does_not_return_a_prediction(self):
        profile, _ = server.runtime()
        session = Mock()
        session.run.side_effect = RuntimeError('local runtime unavailable')
        with patch.object(server, 'runtime', return_value=(profile, session)):
            status, result = self.request('/api/analyze', self.image)
        self.assertEqual(status, 503)
        self.assertTrue(result['retryable'])
        self.assertNotIn('label', result)
        self.assertNotIn('confidence', result)
