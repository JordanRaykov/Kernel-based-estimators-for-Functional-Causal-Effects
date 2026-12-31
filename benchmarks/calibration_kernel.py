"""Exact KRR on nonnegative radii for positive square-root slope functions."""
import numpy as np

from .dgp import make_binary_phase_data
from .estimators import CausalKernelWeights, tune_causal_krr
from .geometry import l2_norm
from .run import _append_metric_rows, _radial_scale_metrics

KERNEL_METHOD = "KRR-risk-radial"


def radial_risk_minimizer(weights, radii):
    """Minimize the normalized quadratic risk on the nonnegative half-line."""
    weights = np.asarray(weights, dtype=float)
    radii = np.asarray(radii, dtype=float)
    if (weights.ndim != 1 or radii.shape != weights.shape
            or not np.isfinite(weights).all() or not np.isfinite(radii).all()
            or np.any(radii < 0)):
        raise ValueError("Use finite, equally sized weights and nonnegative radii.")
    total = float(weights.sum())
    if total <= 1e-10:
        raise ValueError("Unstable constant reproduction: nonpositive or tiny weight sum.")
    return max(0.0, float((weights / total) @ radii))


def run_kernel_calibration_replication(*, n, replication, seed, n_timepoints,
                                      amplitude_nuisance,
                                      radial_amplitude_confounding=0.18):
    data = make_binary_phase_data(
        n, n_timepoints=n_timepoints, regime="radial_calibration",
        phase_strength=0.0, amplitude_nuisance=amplitude_nuisance,
        amplitude_confounding=radial_amplitude_confounding, seed=seed)
    if not np.all(data.observed_srsfs > 0):
        raise ValueError("The exact radial reduction requires positive SRSFs.")
    radii = np.array([l2_norm(q, data.time) for q in data.observed_srsfs])
    tuning = tune_causal_krr(
        data.treatment, data.covariates, data.observed_srsfs,
        treatment_type="binary", output_grid=data.time,
        regularization_grid=(1e-4, 1e-3, 1e-2, 1e-1), seed=seed)
    weights_model = CausalKernelWeights(
        tuning["regularization"], "binary", tuning["treatment_bandwidth"],
        tuning["covariate_bandwidth"]).fit(data.treatment, data.covariates)
    weights = weights_model.weights_many(np.array([0., 1.]), normalize=False)
    endpoints = np.array([radial_risk_minimizer(w, radii) for w in weights])
    metrics = _radial_scale_metrics(endpoints, data.target_srsfs, data.time)
    metrics.update({
        "minimum_raw_weight_sum": float(weights.sum(axis=1).min()),
        "maximum_normalized_weight_l1": float(np.abs(
            weights / weights.sum(axis=1)[:, None]).sum(axis=1).max()),
        "boundary_endpoint_count": float(np.count_nonzero(endpoints == 0)),
        "closed_form_radial_final_argmins": 2.0,
    })
    return _append_metric_rows(dict(
        experiment="kurisu_calibration", n=n, replication=replication, seed=seed,
        regime="radial_nuisance_calibration", target_status=data.target_status,
        phase_strength=0.0, nuisance_regime=amplitude_nuisance,
        propensity_regime="not_applicable", method=KERNEL_METHOD,
        regularization=tuning["regularization"],
        treatment_bandwidth=tuning["treatment_bandwidth"],
        covariate_bandwidth=tuning["covariate_bandwidth"], output_operator="identity"), metrics)
