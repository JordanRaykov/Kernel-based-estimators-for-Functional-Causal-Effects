"""Paired simulations and their population targets."""

import unittest

import numpy as np

from benchmarks import two_peak
from benchmarks.dgp import binary_noise_spec, make_binary_hilbert_data, make_continuous_dose_data
from benchmarks.nonmonotone import normalized_ipw


class ExperimentTests(unittest.TestCase):
    def test_binary_noise_has_matched_energy(self):
        time = np.linspace(0, 1, 61)
        draws = []
        for scenario in ("rough_measurement", "smooth_matched_energy"):
            structure, scale, energy = binary_noise_spec(scenario, time)
            data = make_binary_hilbert_data(
                50, n_timepoints=len(time), noise_structure=structure, noise_scale=scale, seed=17
            )
            draws.append((energy, data))
        (rough_energy, rough), (smooth_energy, smooth) = draws
        self.assertAlmostEqual(rough_energy, smooth_energy, places=14)
        np.testing.assert_array_equal(rough.treatment, smooth.treatment)
        np.testing.assert_array_equal(rough.target_means, smooth.target_means)
        self.assertFalse(np.allclose(rough.outcomes, smooth.outcomes))

    def test_continuous_noise_preserves_dose_response(self):
        settings = dict(n=50, seed=4, overlap_mixture=0.2)
        rough = make_continuous_dose_data(noise_structure="rough_measurement", **settings)
        smooth = make_continuous_dose_data(noise_structure="smooth_process", **settings)
        np.testing.assert_array_equal(rough.treatment, smooth.treatment)
        np.testing.assert_array_equal(rough.covariates, smooth.covariates)
        np.testing.assert_array_equal(rough.target_surface, smooth.target_surface)
        self.assertFalse(np.allclose(rough.outcomes, smooth.outcomes))

    def test_paired_warpings_preserve_amplitudes_and_ipw(self):
        plain = two_peak.make_data(50, seed=512, phase_strength=0.0)
        warped = two_peak.make_data(50, seed=512, phase_strength=0.65)
        for key in ("amplitudes", "treatment", "covariates", "propensity"):
            np.testing.assert_array_equal(plain[key], warped[key])
        self.assertFalse(np.allclose(plain["observed"], warped["observed"]))
        d, p = plain["treatment"], plain["propensity"]
        for arm in (0, 1):
            raw = (d == arm) / (p if arm else 1 - p)
            np.testing.assert_allclose(normalized_ipw(d, p, arm), raw / raw.sum())

    def test_timing_only_changes_mean_curve_but_preserves_amplitude(self):
        control, treated = two_peak.population_curves(3, 710, 0.65, 121, scenario="timing_only")
        np.testing.assert_array_equal(control["amplitudes"], treated["amplitudes"])
        difference = treated["exact_curves"].mean(axis=0) - control["exact_curves"].mean(axis=0)
        self.assertGreater(np.linalg.norm(difference), 0.1)
