"""Fisher–Rao alignment and constrained amplitude estimation."""

import unittest

import numpy as np

from benchmarks.geometry import l2_distance, log_derivative_warp, quotient_distance, warp_srsf
from benchmarks.nonmonotone import intrinsic_h1, signature
from benchmarks.two_peak import SIGNS, candidate_grid, fit_risk, four_run_distances_squared


class GeometryTests(unittest.TestCase):
    def test_alignment_recovers_a_warped_srsf(self):
        t = np.linspace(0, 1, 81)
        q = 0.8 + 0.25 * np.exp(-0.5 * ((t - 0.35) / 0.08) ** 2)
        gamma = log_derivative_warp(t, np.array([0.45, -0.25]))
        warped = warp_srsf(q, t, gamma)
        distance = quotient_distance(
            q, warped, t, n_basis=2, n_starts=2, maxiter=80, random_state=1
        )
        self.assertLess(distance, 0.35 * l2_distance(q, warped, t))

    def test_sign_runs_split_at_zero_crossings(self):
        signs, amplitudes = signature(np.array([2.0, -1.0, 2.0]), np.array([0.0, 0.5, 1.0]))
        np.testing.assert_array_equal(signs, [1, -1, 1])
        np.testing.assert_allclose(amplitudes**2, [4 / 9, 1 / 9, 4 / 9])

    def test_four_run_distance_with_cross_pooling(self):
        a = np.array([[10.0, 10.0, 1.0, 1.0], [1.0, 1.0, 10.0, 10.0]])
        distances = four_run_distances_squared(a, a)
        expected = 404 - 40 * np.sqrt(101)
        np.testing.assert_allclose(distances, [[0.0, expected], [expected, 0.0]], atol=1e-12)

    def test_signed_risk_and_sobolev_bound(self):
        # Both inputs are feasible, but their signed average exceeds the bound.
        a = np.array([[1.25] * 4, [0.75] * 4])
        weights = np.array([1.2, -0.2])
        self.assertLess(max(intrinsic_h1(SIGNS, row) for row in a), 24.0)
        self.assertGreater(intrinsic_h1(SIGNS, weights @ a), 24.0)
        grid = candidate_grid(4, bound=24.0)
        fit = fit_risk(a, weights, grid, bound=24.0)
        center = np.array(fit["amplitude"])
        risk = weights @ four_run_distances_squared(a, center)[:, 0]
        self.assertAlmostEqual(fit["risk"], risk)
        self.assertLessEqual(risk, (weights @ four_run_distances_squared(a, grid)).min() + 1e-10)
        self.assertLessEqual(intrinsic_h1(SIGNS, center), 24.0 + 1e-8)
