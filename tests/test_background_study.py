import base64
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import server
from ml import pair_registry
from ml.make_field_splits import capture_groups


class BackgroundStudyTests(unittest.TestCase):
    def setUp(self):
        self.data = dict(verified=True, plant_id='farm-A', session_id='day-3', leaf_id='L1',
                         label_evidence='Test fixture', natural='YQ==', plain='Yg==')

    def test_unverified_identical_or_reference_inputs_cannot_enter_study(self):
        reference = base64.b64encode((server.WEB / 'samples/healthy.jpg').read_bytes()).decode()
        for change in [dict(verified=False), dict(plain='YQ=='), dict(natural=reference), dict(session_id='unknown')]:
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                server.compare_backgrounds(dict(self.data, **change))

    def test_photos_and_linked_groups_are_excluded_even_across_sources(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(pair_registry, 'LOG', Path(folder) / 'log'):
            record = dict(self.data, natural={'sha256':'a'}, plain={'sha256':'b'})
            pair_registry.record_pair(record)
            rows = [dict(id='1',sha256='a',source='A',session_id='other'),
                    dict(id='2',sha256='c',source='A',session_id='other'),
                    dict(id='3',sha256='d',source='B',plant_id='farm-A'),
                    dict(id='4',sha256='e',source='A')]
            groups = capture_groups(rows)
            blocked = pair_registry.exposed_groups(rows, groups)
            self.assertEqual([key for key in groups if groups[key] in blocked], ['1','2','3'])
