import numpy as np

from KernelRidgeRegressionCausalEstimator import KernelRidgeRegressionCausalEstimator
from benchmarks.dgp import binary_noise_spec, make_binary_hilbert_data
from benchmarks.estimators import tune_causal_krr
from benchmarks.geometry import l2_distance
from benchmarks.run import BINARY_COMMON_REGULARIZATION_GRID
from benchmarks.two_peak import (
    candidate_grid,
    fit_risk,
    four_run_distances_squared,
    make_data,
)
from benchmarks.two_peak_cv import select_ridge


def common_time(seed=13):
    """Estimate the time-specific treatment effect on a common observation grid."""
    noise, scale, _ = binary_noise_spec("rough_measurement", np.linspace(0, 1, 61))
    data = make_binary_hilbert_data(
        100, n_timepoints=61, noise_scale=scale, noise_structure=noise, seed=seed
    )
    fit = tune_causal_krr(
        data.treatment,
        data.covariates,
        data.outcomes,
        treatment_type="binary",
        output_grid=data.time,
        regularization_grid=BINARY_COMMON_REGULARIZATION_GRID,
        output_operator_grid=("identity", "rbf", "covariance"),
        output_bandwidth_grid=(0.02, 0.04, 0.08, 0.16),
        output_shrinkage_grid=(0.05, 0.20),
        validation_fraction=0.35,
        validation_repeats=5,
        validation_target="partial_mean_ipw",
        selection_rule="one_standard_error",
        preferred_output_operator="identity",
        seed=seed,
    )
    model = KernelRidgeRegressionCausalEstimator(
        lambd1=fit["regularization"],
        kernel_sigma=fit["covariate_bandwidth"],
        output_operator=fit["output_operator"],
        output_bandwidth=fit["output_bandwidth"],
        output_shrinkage=fit["output_shrinkage"],
    )
    model.fit(data.covariates, D=data.treatment, Y=data.outcomes, output_grid=data.time)
    delta = model.contrast()
    # Population curves enter only when scoring the fitted contrast.
    truth = data.target_means[1] - data.target_means[0]
    print(
        f"Common time: KRR-AD selected {fit['output_operator']} (ridge {fit['regularization']:g})"
    )
    print(f"Effect-curve L2 error: {l2_distance(delta, truth, data.time):.5f}")
    return delta


def amplitude(seed=13):
    """Estimate two restricted amplitude centers on a separate two-peak sample."""
    data = make_data(100, seed=seed, phase_strength=0.65)
    # Sign-run amplitudes reconstructed from observed SRSFs, without oracle heights.
    observed = np.stack([a for _, a in data["signatures"]])
    ridge, _ = select_ridge(data["treatment"], data["covariates"], observed)
    model = KernelRidgeRegressionCausalEstimator(lambd1=ridge)
    model.fit(data["covariates"], D=data["treatment"], Y=data["reconstructed_curves"])
    weights = model.weights([0, 1])
    grid = candidate_grid(levels=7, bound=24)
    fits = [fit_risk(observed, w, grid, bound=24) for w in weights]
    mu0, mu1 = [fit["amplitude"] for fit in fits]
    distance = np.sqrt(four_run_distances_squared(mu0, mu1)[0, 0])
    print(f"Two peaks: KRR quotient (ridge {ridge:g})")
    print(f"Estimated Fisher–Rao amplitude contrast: {distance:.5f}")
    return fits


if __name__ == "__main__":
    common_time()
    amplitude()
