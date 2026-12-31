"""Basic numerical checks for the causal kernel estimator."""

import unittest

import numpy as np

from KernelRidgeRegressionCausalEstimator import KernelRidgeRegressionCausalEstimator
from benchmarks.estimators import CausalKRR


class EstimatorTests(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(-1, 1, 24)[:, None]
        self.d = np.tile([0, 1], 12)
        self.y = 2.0 + self.x + self.d[:, None] * np.arange(4)
        self.model = KernelRidgeRegressionCausalEstimator(0.01)

    def test_partial_means_and_contrast(self):
        self.model.fit(self.x, D=self.d, Y=self.y)
        reference = self.x[:7]
        direct = CausalKRR(0.01, treatment_type="binary").fit(self.d, self.x, self.y)
        means = self.model.partial_mean([0, 1], reference)
        for arm in (0, 1):
            predictions = direct.conditional(np.full(len(reference), arm), reference)
            np.testing.assert_allclose(means[arm], predictions.mean(axis=0))
        contrast = self.model.contrast(reference_covariates=reference)
        np.testing.assert_allclose(contrast, means[1] - means[0])

    def test_continuous_doses_and_output_operators(self):
        d = np.linspace(0, 1, len(self.x))
        for op in ("identity", "rbf", "covariance"):
            with self.subTest(operator=op):
                params = dict(output_operator=op, output_bandwidth=0.3)
                model = KernelRidgeRegressionCausalEstimator(
                    0.001, treatment="continuous", **params
                )
                model.fit(self.x, D=d, Y=self.y)
                direct = CausalKRR(0.001, treatment_type="continuous", **params).fit(
                    d, self.x, self.y
                )
                for dose in (0.25, 0.75):
                    predictions = direct.conditional(np.full(len(d), dose), self.x)
                    np.testing.assert_allclose(
                        model.predict(D_new=[dose])[0], predictions.mean(axis=0)
                    )

    def test_shared_weights_for_candidate_losses(self):
        self.model.fit(self.x, D=self.d, Y=self.y[:, 1])
        weights = self.model.weights([0, 1])
        losses = (self.y[:, 1, None] - np.arange(5)) ** 2
        np.testing.assert_allclose(weights.sum(axis=1), 1.0)
        np.testing.assert_allclose(self.model.causal_risk([0, 1], losses), weights @ losses)

    def test_quotient_center_of_identical_curves(self):
        t = np.linspace(0, 1, 31)
        self.model.fit(self.x, D=self.d, Y=np.tile(t, (len(self.x), 1)), output_grid=t)
        fit = self.model.quotient_center(1, random_state=0)
        np.testing.assert_allclose(fit.mean, 1.0, atol=1e-6)
        self.assertAlmostEqual(fit.objective, 0.0, places=8)
