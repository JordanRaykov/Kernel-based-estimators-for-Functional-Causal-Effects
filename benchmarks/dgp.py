"""Data-generating processes tied to the manuscript's estimands."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import erf, expit

from .geometry import curve_from_srsf, log_derivative_warp, warp_srsf


def _bump(time: np.ndarray, center: float, width: float) -> np.ndarray:
    return np.exp(-0.5 * ((time - center) / width) ** 2)


def _three_peak_profile(
    time: np.ndarray,
    *,
    amplitudes: tuple[float, float, float] = (1.0, 1.0, 1.0),
    width: float = 2.5 / 48.0,
) -> np.ndarray:
    """Three-feature profile used in the original synthetic experiments."""
    centers = (6.0 / 24.0, 14.0 / 24.0, 20.0 / 24.0)
    return sum(
        amplitude * _bump(time, center, width)
        for amplitude, center in zip(amplitudes, centers)
    )


def _half_circle_profile(time: np.ndarray) -> np.ndarray:
    mapped = 2.0 * np.asarray(time, dtype=float) - 1.0
    return np.sqrt(np.clip(1.0 - mapped**2, 0.0, None))


def _smooth_noise(
    rng: np.random.Generator, n: int, time: np.ndarray, scale: float
) -> np.ndarray:
    basis = np.column_stack(
        [
            np.ones_like(time),
            np.sin(np.pi * time),
            np.cos(2.0 * np.pi * time),
            np.sin(3.0 * np.pi * time),
        ]
    )
    coefficients = rng.normal(scale=scale, size=(n, basis.shape[1]))
    return coefficients @ basis.T


def _rough_measurement_noise(
    rng: np.random.Generator, n: int, time: np.ndarray, scale: float
) -> np.ndarray:
    """High-frequency measurement error superimposed on the original signal."""
    basis = np.column_stack(
        [
            np.sin(8.0 * np.pi * time),
            np.cos(10.0 * np.pi * time),
            np.sin(14.0 * np.pi * time),
            np.cos(18.0 * np.pi * time),
        ]
    )
    coefficients = rng.normal(scale=scale, size=(n, basis.shape[1]))
    white_noise = rng.normal(
        scale=0.35 * scale, size=(n, np.asarray(time).size)
    )
    return coefficients @ basis.T + white_noise


def _outcome_noise(
    rng: np.random.Generator,
    n: int,
    time: np.ndarray,
    scale: float,
    structure: str,
) -> np.ndarray:
    if structure == "smooth_process":
        return _smooth_noise(rng, n, time, scale)
    if structure == "rough_measurement":
        return _rough_measurement_noise(rng, n, time, scale)
    raise ValueError(
        "noise_structure must be 'smooth_process' or 'rough_measurement'."
    )


def _binary_target_profiles(time: np.ndarray) -> np.ndarray:
    """Return the two nonmonotone three-feature population mean curves."""
    peak_profile = _three_peak_profile(
        time, amplitudes=(1.0, 0.95, 0.80)
    )
    baseline = 0.58 + 0.10 * peak_profile
    treatment_effect = 0.24 * peak_profile
    return np.stack([baseline, baseline + treatment_effect])


BINARY_COMMON_REGIMES = (
    "smooth_process", "rough_measurement", "smooth_matched_energy"
)


def expected_noise_energy(
    time: np.ndarray, structure: str, scale: float
) -> float:
    """Expected squared L2 error under trapezoidal integration on the observation grid."""
    time = np.asarray(time, dtype=float)
    if time.ndim != 1 or time.size < 2 or not np.all(np.diff(time) > 0):
        raise ValueError("time must be a strictly increasing one-dimensional grid")
    if not np.isfinite(time).all() or not np.isfinite(scale) or scale < 0:
        raise ValueError("time and nonnegative scale must be finite")
    if structure == "smooth_process":
        variance = (1 + np.sin(np.pi * time)**2
                    + np.cos(2 * np.pi * time)**2
                    + np.sin(3 * np.pi * time)**2)
    elif structure == "rough_measurement":
        variance = (np.sin(8 * np.pi * time)**2
                    + np.cos(10 * np.pi * time)**2
                    + np.sin(14 * np.pi * time)**2
                    + np.cos(18 * np.pi * time)**2 + 0.35**2)
    else:
        raise ValueError(f"Unknown noise structure: {structure}")
    return float(scale**2 * np.trapezoid(variance, time))


def binary_noise_spec(regime: str, time: np.ndarray) -> tuple[str, float, float]:
    """Return noise structure, coefficient SD and expected grid energy."""
    if regime == "smooth_process":
        structure, scale = "smooth_process", 0.015
    elif regime == "rough_measurement":
        structure, scale = "rough_measurement", 0.06
    elif regime == "smooth_matched_energy":
        structure = "smooth_process"
        target = expected_noise_energy(time, "rough_measurement", 0.06)
        scale = float(np.sqrt(target / expected_noise_energy(time, structure, 1.0)))
    else:
        raise ValueError(f"Unknown binary output regime: {regime}")
    return structure, scale, expected_noise_energy(time, structure, scale)


@dataclass(frozen=True)
class BinaryHilbertData:
    """Binary functional outcomes on a common Hilbert output grid."""

    time: np.ndarray
    treatment: np.ndarray
    covariates: np.ndarray
    outcomes: np.ndarray
    potential_outcomes: np.ndarray
    target_means: np.ndarray
    propensity: np.ndarray
    noise_structure: str


def make_binary_hilbert_data(
    n: int,
    *,
    n_timepoints: int = 81,
    confounding_strength: float = 0.08,
    noise_scale: float = 0.015,
    noise_structure: str = "smooth_process",
    seed: int | None = None,
) -> BinaryHilbertData:
    """Draw both potential curves and assign treatment with propensity in [0.05, 0.95]."""
    rng = np.random.default_rng(seed)
    time = np.linspace(0.0, 1.0, n_timepoints)
    covariates = rng.normal(size=(n, 3))
    propensity = np.clip(
        expit(-0.1 + 0.8 * covariates[:, 0] - 0.55 * covariates[:, 1]),
        0.05,
        0.95,
    )
    treatment = rng.binomial(1, propensity, size=n).astype(float)

    target_means = _binary_target_profiles(time)
    nuisance_direction = _three_peak_profile(
        time, amplitudes=(1.0, 1.0, 0.45), width=3.0 / 48.0
    )
    shared_disturbance = (
        confounding_strength
        * covariates[:, 1, None]
        * nuisance_direction[None, :]
        + _outcome_noise(
            rng, n, time, noise_scale, noise_structure
        )
    )
    potential_outcomes = (
        target_means[None, :, :] + shared_disturbance[:, None, :]
    )
    outcomes = potential_outcomes[
        np.arange(n), treatment.astype(int)
    ]
    return BinaryHilbertData(
        time=time,
        treatment=treatment,
        covariates=covariates,
        outcomes=outcomes,
        potential_outcomes=potential_outcomes,
        target_means=target_means,
        propensity=propensity,
        noise_structure=noise_structure,
    )


@dataclass(frozen=True)
class BinaryPhaseData:
    time: np.ndarray
    treatment: np.ndarray
    covariates: np.ndarray
    curves: np.ndarray
    observed_srsfs: np.ndarray
    latent_srsfs: np.ndarray
    observed_potential_srsfs: np.ndarray
    latent_potential_srsfs: np.ndarray
    target_srsfs: np.ndarray
    target_curves: np.ndarray
    propensity: np.ndarray
    warps: np.ndarray
    potential_warps: np.ndarray
    regime: str
    target_status: str
    phase_strength: float
    amplitude_nuisance: str
    amplitude_scales: np.ndarray | None = None


def make_binary_phase_data(
    n: int,
    *,
    n_timepoints: int = 81,
    regime: str = "amplitude_phase",
    phase_strength: float = 0.65,
    amplitude_nuisance: str = "affine",
    amplitude_confounding: float = 0.08,
    noise_scale: float = 0.015,
    noise_structure: str = "smooth_process",
    seed: int | None = None,
) -> BinaryPhaseData:
    """Generate curves with treatment-dependent phase.

    The radial model has known quotient centers. With additive noise the structural
    templates are only references. Pure re-timing gives zero amplitude contrast."""
    valid_regimes = {
        "pure_phase",
        "amplitude_phase",
        "mixed",
        "radial_calibration",
    }
    if regime not in valid_regimes:
        raise ValueError(f"regime must be one of {sorted(valid_regimes)}")
    if amplitude_nuisance not in {"affine", "nonlinear"}:
        raise ValueError("amplitude_nuisance must be 'affine' or 'nonlinear'.")
    rng = np.random.default_rng(seed)
    time = np.linspace(0.0, 1.0, n_timepoints)
    covariates = rng.normal(size=(n, 3))
    if regime == "radial_calibration":
        # Uniform bounded covariates match Kurisu et al.'s calibration style,
        # keep the logistic propensity inside the stated overlap bounds, and
        # give the nonlinear bump an analytic centering constant. In the
        # affine case the global-Frechet nuisance model is correctly specified; in the
        # nonlinear case local Frechet regression has a genuine flexibility
        # advantage.  The transform is deterministic, so seeds remain paired
        # across the two nuisance specifications and every phase strength.
        covariates = rng.uniform(-1.0, 1.0, size=(n, 3))
        # V_2 is the dominant confounder. Omitting it from the fitted
        # propensity is therefore a material misspecification, while V_1
        # still supplies genuine treatment information to the reduced model.
        propensity_linear_predictor = (
            -0.3 + 0.4 * covariates[:, 0] + 1.5 * covariates[:, 1]
        )
    else:
        propensity_linear_predictor = (
            -0.1 + 0.8 * covariates[:, 0] - 0.55 * covariates[:, 1]
        )
    propensity_bounds = (
        (0.10, 0.90) if regime == "radial_calibration" else (0.05, 0.95)
    )
    propensity = np.clip(expit(propensity_linear_predictor), *propensity_bounds)
    treatment = rng.binomial(1, propensity, size=n).astype(float)

    # Preserve the three-peak amplitude representation used in the original
    # experiments while keeping the Fisher--Rao construction separate from
    # the common-Hilbert binary outcome experiment.
    q0, amplitude_target = _binary_target_profiles(time)
    amplitude_direction = amplitude_target - q0
    has_amplitude = regime in {
        "amplitude_phase",
        "mixed",
        "radial_calibration",
    }
    q1 = q0 + float(has_amplitude) * amplitude_direction
    target_srsfs = np.stack([q0, q1])
    target_curves = np.stack(
        [curve_from_srsf(target, time) for target in target_srsfs]
    )

    amplitude_scales = None
    if regime == "radial_calibration":
        target_status = "exact_quotient_endpoints_and_contrast"
        if abs(amplitude_confounding) + abs(noise_scale) >= 1.0:
            raise ValueError(
                "The radial calibration requires "
                "abs(amplitude_confounding) + abs(noise_scale) < 1."
            )
        # Under intervention, V_2 is centered and symmetrically distributed.
        # The affine signal is odd; the nonlinear bump is centered explicitly.
        # The independent uniform term is centered as well, so E(A)=1 while A
        # stays positive and bounded. Dependence on V_2 retains observational
        # confounding.
        nuisance_coordinate = covariates[:, 1]
        if amplitude_nuisance == "affine":
            nuisance_signal = nuisance_coordinate
        else:
            # A localized smooth bump gives local Frechet regression a
            # meaningful advantage over a global affine fit. Its analytic
            # mean under Uniform[-1, 1] is removed so the closed-form marginal
            # quotient endpoints remain exact.
            bump_precision = 12.0
            bump_center = 0.35
            root_precision = np.sqrt(bump_precision)
            bump_mean = np.sqrt(np.pi) / (4.0 * root_precision) * (
                erf(root_precision * (1.0 - bump_center))
                - erf(root_precision * (-1.0 - bump_center))
            )
            nuisance_signal = (
                np.exp(
                    -bump_precision
                    * (nuisance_coordinate - bump_center) ** 2
                )
                - bump_mean
            )
        amplitude_scales = (
            1.0
            + amplitude_confounding * nuisance_signal
            + noise_scale * rng.uniform(-1.0, 1.0, size=n)
        )
        latent_potential_srsfs = (
            amplitude_scales[:, None, None]
            * target_srsfs[None, :, :]
        )
    else:
        target_status = (
            "exact_zero_quotient_contrast_only"
            if regime == "pure_phase"
            else "structural_quotient_reference_only"
        )
        nuisance_direction = _three_peak_profile(
            time, amplitudes=(1.0, 1.0, 0.45), width=3.0 / 48.0
        )
        shared_amplitude_disturbance = (
            amplitude_confounding
            * covariates[:, 1, None]
            * nuisance_direction[None, :]
            + _outcome_noise(rng, n, time, noise_scale, noise_structure)
        )
        latent_potential_srsfs = (
            target_srsfs[None, :, :]
            + shared_amplitude_disturbance[:, None, :]
        )

    treatment_indices = treatment.astype(int)
    latent_srsfs = latent_potential_srsfs[
        np.arange(n), treatment_indices
    ]

    treatment_phase = (
        0.75
        if regime in {"pure_phase", "mixed", "radial_calibration"}
        else 0.0
    )
    shared_second_warp_component = rng.normal(scale=0.20, size=n)
    shared_third_warp_component = rng.normal(scale=0.18, size=n)
    potential_coefficients = np.empty((n, 2, 3))
    for arm in (0, 1):
        potential_coefficients[:, arm] = np.column_stack(
            [
                phase_strength
                * (0.70 * covariates[:, 0] + treatment_phase * arm),
                phase_strength
                * (0.45 * covariates[:, 2] + shared_second_warp_component),
                phase_strength * shared_third_warp_component,
            ]
        )
    potential_warps = np.empty((n, 2, n_timepoints))
    observed_potential_srsfs = np.empty_like(latent_potential_srsfs)
    for i in range(n):
        for arm in (0, 1):
            potential_warps[i, arm] = log_derivative_warp(
                time, potential_coefficients[i, arm]
            )
            observed_potential_srsfs[i, arm] = warp_srsf(
                latent_potential_srsfs[i, arm],
                time,
                potential_warps[i, arm],
            )

    warps = potential_warps[np.arange(n), treatment_indices]
    observed_srsfs = observed_potential_srsfs[
        np.arange(n), treatment_indices
    ]
    curves = np.empty_like(latent_srsfs)
    for i in range(n):
        curves[i] = curve_from_srsf(observed_srsfs[i], time)

    return BinaryPhaseData(
        time=time,
        treatment=treatment,
        covariates=covariates,
        curves=curves,
        observed_srsfs=observed_srsfs,
        latent_srsfs=latent_srsfs,
        observed_potential_srsfs=observed_potential_srsfs,
        latent_potential_srsfs=latent_potential_srsfs,
        target_srsfs=target_srsfs,
        target_curves=target_curves,
        propensity=propensity,
        warps=warps,
        potential_warps=potential_warps,
        regime=regime,
        target_status=target_status,
        phase_strength=phase_strength,
        amplitude_nuisance=amplitude_nuisance,
        amplitude_scales=amplitude_scales,
    )


@dataclass(frozen=True)
class ContinuousDoseData:
    time: np.ndarray
    treatment: np.ndarray
    covariates: np.ndarray
    covariate_scores: np.ndarray
    outcomes: np.ndarray
    evaluation_doses: np.ndarray
    target_surface: np.ndarray
    noise_structure: str


def continuous_target_surface(
    doses: np.ndarray, time: np.ndarray
) -> np.ndarray:
    doses = np.asarray(doses, dtype=float).reshape(-1)
    arc = _half_circle_profile(time)
    peaks = _three_peak_profile(time, amplitudes=(1.0, 0.95, 0.80))
    original_profile = 0.55 * arc + 0.50 * peaks
    shape_direction = _three_peak_profile(
        time, amplitudes=(1.0, 0.0, -0.70), width=3.0 / 48.0
    )
    dose_scale = doses + 0.25 * np.sin(np.pi * doses)
    return (
        dose_scale[:, None] * original_profile[None, :]
        + 0.25
        * (doses * (1.0 - doses))[:, None]
        * shape_direction[None, :]
    )


def make_continuous_dose_data(
    n: int,
    *,
    n_timepoints: int = 81,
    n_evaluation_doses: int = 41,
    noise_scale: float = 0.06,
    noise_structure: str = "smooth_process",
    evaluation_bounds: tuple[float, float] = (0.10, 0.90),
    seed: int | None = None,
    overlap_mixture: float | None = None,
    signal_detail: float = 0.0,
) -> ContinuousDoseData:
    """Generate a nonlinear dose response with a functional confounder.

    Its centered basis scores drive treatment and outcome. Averaging over them
    gives continuous_target_surface."""
    rng = np.random.default_rng(seed)
    time = np.linspace(0.0, 1.0, n_timepoints)

    lower_dose, upper_dose = map(float, evaluation_bounds)
    if not 0.0 < lower_dose < upper_dose < 1.0:
        raise ValueError("evaluation_bounds must lie strictly inside (0, 1).")

    covariate_scores = rng.normal(size=(n, 5))
    covariate_basis = np.column_stack(
        [
            np.sin(np.pi * time),
            _bump(time, 0.35, 0.13),
            np.cos(2.0 * np.pi * time),
            np.sin(3.0 * np.pi * time),
            _bump(time, 0.78, 0.10),
        ]
    )
    basis_norms = np.sqrt(
        np.maximum(np.trapezoid(covariate_basis**2, time, axis=0), 1e-12)
    )
    covariate_basis = covariate_basis / basis_norms[None, :]
    covariates = covariate_scores @ covariate_basis.T

    treatment = expit(
        0.65 * covariate_scores[:, 0]
        - 0.45 * covariate_scores[:, 1]
        + 0.85 * rng.normal(size=n)
    )
    if overlap_mixture is None:
        # Preserve the original generator for legacy callers.
        treatment = np.clip(treatment, 0.01, 0.99)
    else:
        if not 0 <= overlap_mixture < 1:
            raise ValueError("overlap_mixture must lie in [0, 1).")
        # Independent stream keeps latent curves and outcome noise paired with
        # the old design and across mixture probabilities.
        assignment_rng = np.random.default_rng(np.random.SeedSequence([seed, 1701]) if seed is not None else None)
        uniform_component = assignment_rng.uniform(size=n) < overlap_mixture
        uniform_doses = assignment_rng.uniform(size=n)
        treatment = np.where(uniform_component, uniform_doses, treatment)

    observed_target = continuous_target_surface(treatment, time)
    observed_target += signal_detail * np.sin(2 * np.pi * treatment[:, None]) * np.sin(8 * np.pi * time[None, :])
    covariate_effect = (
        0.32
        * covariate_scores[:, 0, None]
        * np.sin(np.pi * time)[None, :]
        - 0.24
        * covariate_scores[:, 1, None]
        * _bump(time, 0.62, 0.14)[None, :]
        + 0.18
        * covariate_scores[:, 2, None]
        * np.cos(2.0 * np.pi * time)[None, :]
    )
    outcomes = observed_target + covariate_effect + _outcome_noise(
        rng, n, time, noise_scale, noise_structure
    )
    evaluation_doses = np.linspace(
        lower_dose, upper_dose, n_evaluation_doses
    )
    target_surface = continuous_target_surface(evaluation_doses, time)
    target_surface += signal_detail * np.sin(2 * np.pi * evaluation_doses[:, None]) * np.sin(8 * np.pi * time[None, :])
    return ContinuousDoseData(
        time=time,
        treatment=treatment,
        covariates=covariates,
        covariate_scores=covariate_scores,
        outcomes=outcomes,
        evaluation_doses=evaluation_doses,
        target_surface=target_surface,
        noise_structure=noise_structure,
    )
