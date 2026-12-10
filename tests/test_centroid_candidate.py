import unittest

import numpy as np

from ml.evaluate_centroids import train_centroids


class CentroidTests(unittest.TestCase):
    def test_each_photo_has_equal_weight_and_manifest_class_order_is_preserved(self):
        classes = ['healthy', 'blight']
        features = [[10., 0.], [0., 2.], [-1., 0.]]
        centers = train_centroids(features, ['blight', 'blight', 'healthy'], classes)
        np.testing.assert_allclose(centers, [[-1., 0.], [2**-0.5, 2**-0.5]])
        with self.assertRaises(ValueError):
            train_centroids(features[:2], ['blight', 'blight'], classes)
