"""Fast smoke tests for the EEG cross-session pipeline."""

import unittest

import numpy as np

from bci_drift_pipeline.cli import parse_fracs, parse_subjects
from bci_drift_pipeline.core import euclidean_align, riemannian_ts_features


class TestCLI(unittest.TestCase):
    def test_subjects(self):
        self.assertEqual(parse_subjects("1-3,5"), [1, 2, 3, 5])
        self.assertIsNone(parse_subjects("all"))

    def test_fracs(self):
        self.assertEqual(parse_fracs("0.1,0.25"), (0.1, 0.25))


class TestCore(unittest.TestCase):
    def test_euclidean_align_shape_and_mean_cov(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(8, 4, 100))
        Y = euclidean_align(X)
        self.assertEqual(Y.shape, X.shape)
        covs = np.einsum("nct,ndt->ncd", Y, Y) / Y.shape[2]
        mean_cov = covs.mean(axis=0)
        np.testing.assert_allclose(mean_cov, np.eye(4), atol=1e-3)

    def test_riemannian_ts_features(self):
        rng = np.random.default_rng(1)
        Xs = rng.normal(size=(10, 5, 80))
        Xt = rng.normal(size=(7, 5, 80))
        Fs, Ft = riemannian_ts_features(Xs, Xt)
        self.assertEqual(Fs.shape, (10, 15))
        self.assertEqual(Ft.shape, (7, 15))
        self.assertTrue(np.isfinite(Fs).all())
        self.assertTrue(np.isfinite(Ft).all())


if __name__ == "__main__":
    unittest.main()
