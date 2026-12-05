import base64
import hashlib
from http.client import HTTPConnection
import importlib.util
import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest.mock import Mock, patch

import server


AVAILABLE = all(importlib.util.find_spec(name) for name in ('numpy', 'PIL', 'onnxruntime'))


@unittest.skipUnless(AVAILABLE and (server.BUNDLE / 'classifier.onnx').is_file(), 'Local model required')
class LocalModelRecoveryTests(unittest.TestCase):
    def setUp(self):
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
