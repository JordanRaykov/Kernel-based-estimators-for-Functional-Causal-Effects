"""Paired binary and continuous simulations for the common-time and radial studies."""

import csv
import json
from pathlib import Path
import numpy as np

from .curve_fits import fit_binary_curves, BINARY_COMMON_REGULARIZATION_GRID, QUICK_REGULARIZATION_GRID
from .dgp import (
    BINARY_COMMON_REGIMES,
    binary_noise_spec,
    make_binary_hilbert_data,
    make_binary_phase_data,
    make_continuous_dose_data,
)
from .estimators import (
    CausalKRR,
    CausalKernelWeights,
    intrinsic_quotient_mean_at_dose,
    kurisu_quotient_dr_gate,
    kurisu_radial_dr_scales,
    prepare_radial_quotient_gauge,
    tune_causal_krr,
)
from .geometry import l2_norm
from .metrics import (
    contrast_error,
    hilbert_endpoint_metrics,
    integrated_surface_error,
    quotient_endpoint_metrics,
    sup_dose_l2_error,
)


CONTINUOUS_REGULARIZATION_GRID = BINARY_COMMON_REGULARIZATION_GRID
RESULT_FIELDS = [
    "experiment",
    "replication",
    "seed",
    "n",
    "regime",
    "target_status",
    "phase_strength",
    "nuisance_regime",
    "propensity_regime",
    "method",
    "metric",
    "time",
    "dose",
    "value",
    "regularization",
    "treatment_bandwidth",
    "covariate_bandwidth",
    "output_operator",
    "output_bandwidth",
    "output_shrinkage",
    "output_operator_scale",
    "converged",
    "iterations",
    "failed_alignments",
    "alignment_attempts",
    "quotient_step",
    "relative_objective_change",
    "start_objective_spread",
]


def _append_metric_rows(base, metrics):
    return [dict(base, metric=name, value=float(value)) for name, value in metrics.items()]


def _radial_scale_metrics(
    endpoint_scales: np.ndarray,
    target_srsfs: np.ndarray,
    time: np.ndarray,
) -> dict[str, float]:
    """Score exact radial coordinates without registration approximation."""
    endpoint_scales = np.asarray(endpoint_scales, dtype=float).reshape(2)
    target_scales = np.asarray([l2_norm(target, time) for target in target_srsfs])
    signed_errors = endpoint_scales - target_scales
    return {
        "radial_endpoint_scale_error": float(np.mean(np.abs(signed_errors))),
        "radial_max_endpoint_scale_error": float(np.max(np.abs(signed_errors))),
        "radial_scale_bias_control": float(signed_errors[0]),
        "radial_scale_bias_treated": float(signed_errors[1]),
        "estimated_radial_scale_control": float(endpoint_scales[0]),
        "estimated_radial_scale_treated": float(endpoint_scales[1]),
        "true_radial_scale_control": float(target_scales[0]),
        "true_radial_scale_treated": float(target_scales[1]),
    }


def _quotient_solver_fields(results: list) -> dict:
    return {
        "converged": all(result.converged for result in results),
        "iterations": max(result.iterations for result in results),
        "failed_alignments": sum(result.failed_alignments for result in results),
        "alignment_attempts": sum(result.alignment_attempts for result in results),
        "quotient_step": max(result.quotient_step for result in results),
        "relative_objective_change": max(result.relative_objective_change for result in results),
        "start_objective_spread": max(result.start_objective_spread for result in results),
    }


def run_phase_replication(*, n, replication, seed, n_timepoints, quick, phase_strength):
    """Compare registered, unregistered and oracle fits on a shared sample (Fig. S6)."""
    data = make_binary_phase_data(
        n,
        n_timepoints=n_timepoints,
        regime="radial_calibration",
        phase_strength=phase_strength,
        amplitude_nuisance="nonlinear",
        amplitude_confounding=0.18,
        seed=seed,
    )
    t, x, v = data.time, data.treatment, data.covariates
    tuning = tune_causal_krr(
        x,
        v,
        data.observed_srsfs,
        treatment_type="binary",
        output_grid=t,
        regularization_grid=(1e-3, 1e-2) if quick else (1e-4, 1e-3, 1e-2, 1e-1),
        seed=seed,
    )
    common = dict(
        experiment="phase",
        n=n,
        replication=replication,
        seed=seed,
        regime="radial_calibration",
        target_status=data.target_status,
        phase_strength=data.phase_strength,
        nuisance_regime=data.amplitude_nuisance,
        propensity_regime="not_applicable",
        regularization=tuning["regularization"],
    )
    alignment = dict(n_basis=2 if quick else 4, n_starts=1, maxiter=20 if quick else 60)
    solver = dict(
        n_basis=alignment["n_basis"],
        alignment_starts=1,
        mean_starts=1 if quick else 3,
        maxiter=3 if quick else 50,
        alignment_maxiter=alignment["maxiter"],
        tolerance=5e-3 if quick else 5e-4,
        objective_tolerance=5e-3 if quick else 1e-3,
        random_state=seed,
    )
    rows = []

    def score(method, estimates, **fields):
        metrics = quotient_endpoint_metrics(
            estimates, data.target_srsfs, t, alignment_options=alignment
        )
        rows.extend(_append_metric_rows(dict(common, method=method, **fields), metrics))

    weights = CausalKernelWeights(
        tuning["regularization"],
        "binary",
        tuning["treatment_bandwidth"],
        tuning["covariate_bandwidth"],
    ).fit(x, v)
    w = weights.weights_many(np.array([0.0, 1.0]), normalize=True)
    score("KRR-unregistered", w @ data.observed_srsfs)
    score("KRR-oracle-aligned", w @ data.latent_srsfs)
    centers = [
        intrinsic_quotient_mean_at_dose(weights, arm, data.observed_srsfs, t, solver_options=solver)
        for arm in (0.0, 1.0)
    ]
    score(
        "KRR-intrinsic-FR",
        np.stack([fit.mean for fit in centers]),
        **_quotient_solver_fields(centers),
    )

    gauge = prepare_radial_quotient_gauge(x, data.observed_srsfs, t, solver_options=solver)
    fields = _quotient_solver_fields(list(gauge.template_results))
    fields["failed_alignments"] += gauge.failed_subject_alignments
    fields["alignment_attempts"] += gauge.subject_alignment_attempts
    for method in ("global", "local"):
        gate = kurisu_quotient_dr_gate(
            x,
            v,
            data.observed_srsfs,
            t,
            nuisance_method=method,
            nuisance_covariates=v[:, 1:2],
            propensity_covariates=v,
            gauge=gauge,
            solver_options=solver,
            propensity_bounds=(0.10, 0.90),
            moment_scope="arm",
        )
        score(f"Kurisu-DR-GATE-{method}-FR", gate.endpoints, propensity_regime="correct", **fields)
    return rows


def run_kurisu_calibration_replication(
    *,
    n: int,
    replication: int,
    seed: int,
    n_timepoints: int,
    amplitude_nuisance: str,
    radial_amplitude_confounding: float = 0.18,
    kurisu_propensity_regimes: tuple[str, ...] = ("correct", "misspecified"),
    kurisu_global_moment_scope: str = "arm",
) -> list[dict]:
    """Fast phase-invariant calibration of Kurisu's nuisance estimators."""
    data = make_binary_phase_data(
        n,
        n_timepoints=n_timepoints,
        regime="radial_calibration",
        phase_strength=0.0,
        amplitude_nuisance=amplitude_nuisance,
        amplitude_confounding=radial_amplitude_confounding,
        seed=seed,
    )
    observed_scales = np.asarray([l2_norm(outcome, data.time) for outcome in data.observed_srsfs])
    common = {
        "experiment": "kurisu_calibration",
        "replication": replication,
        "seed": seed,
        "n": n,
        "regime": "radial_nuisance_calibration",
        "target_status": data.target_status,
        "phase_strength": 0.0,
        "nuisance_regime": amplitude_nuisance,
    }

    rows = []
    for method in ("global", "local"):
        for propensity in kurisu_propensity_regimes:
            v = data.covariates
            radial = kurisu_radial_dr_scales(
                data.treatment,
                v,
                observed_scales,
                nuisance_method=method,
                nuisance_covariates=v[:, 1:2],
                propensity_covariates=v if propensity == "correct" else v[:, [0, 2]],
                propensity_bounds=(0.10, 0.90),
                moment_scope=kurisu_global_moment_scope,
            )
            metrics = _radial_scale_metrics(radial.endpoint_scales, data.target_srsfs, data.time)
            if radial.local_bandwidths:
                metrics["local_bandwidth_control"], metrics["local_bandwidth_treated"] = (
                    radial.local_bandwidths
                )
            base = dict(common, propensity_regime=propensity, method=f"Kurisu-DR-GATE-{method}-FR")
            rows.extend(_append_metric_rows(base, metrics))
    return rows


def run_binary_common_replication(
    *, n, replication, seed, n_timepoints, output_regime, quick=False
):
    noise, scale, energy = binary_noise_spec(output_regime, np.linspace(0.0, 1.0, n_timepoints))
    data = make_binary_hilbert_data(
        n, n_timepoints=n_timepoints, noise_scale=scale, noise_structure=noise, seed=seed
    )
    fits, tuning = fit_binary_curves(
        data.treatment, data.covariates, data.outcomes, data.time, seed, quick, (0.025, 0.975)
    )
    common = dict(
        experiment="binary_common",
        replication=replication,
        seed=seed,
        n=n,
        regime=f"hilbert_{output_regime}",
    )
    rows = _append_metric_rows(
        dict(common, method="DGP-diagnostics"),
        {"noise_coefficient_sd": scale, "expected_noise_grid_l2_energy": energy},
    )
    labels = {
        "KRR-ID": "Gretton-scalar-KRR",
        "KRR-AD": "Proposed-adaptive-output-KRR",
        "IPW (HT)": "Pointwise-IPW",
        "Pointwise DR": "Pointwise-DR",
        "Hilbert DR-GATE": "Kurisu-DR-GATE",
    }
    for method, label in labels.items():
        selected = tuning.get(method, {})
        settings = {key: selected[key] for key in RESULT_FIELDS if key in selected}
        base = dict(common, method=label, **settings)
        errors = hilbert_endpoint_metrics(fits[method], data.target_means, data.time)
        rows.extend(_append_metric_rows(base, errors))
    return rows


def run_binary_study(
    output,
    sample_sizes,
    replications,
    *,
    experiment="binary_common",
    timepoints=61,
    seed=20260819,
    quick=False,
):
    """Reuse each draw across the noise regimes in Fig. 1 or the phase strengths in Fig. S6."""
    if experiment not in ("binary_common", "phase"):
        raise ValueError("Expected binary_common or phase.")
    if quick:
        sample_sizes, replications, timepoints = [40], 1, 41
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    phase_strengths = (0.0, 0.35, 0.65, 0.95)
    seeds = iter(np.random.SeedSequence(seed).spawn(len(sample_sizes) * replications))
    count = 0
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for n in sample_sizes:
            for rep in range(replications):
                args = dict(
                    n=n,
                    replication=rep,
                    seed=int(next(seeds).generate_state(1)[0]),
                    n_timepoints=timepoints,
                    quick=quick,
                )
                print(f"{experiment} n={n}, replication {rep + 1}/{replications}", flush=True)
                if experiment == "binary_common":
                    runs = (
                        run_binary_common_replication(**args, output_regime=regime)
                        for regime in BINARY_COMMON_REGIMES
                    )
                else:
                    runs = (
                        run_phase_replication(**args, phase_strength=tau) for tau in phase_strengths
                    )
                for rows in runs:
                    writer.writerows(rows)
                    count += len(rows)
    settings = dict(
        experiment=experiment,
        sample_sizes=sample_sizes,
        replications=replications,
        seed=seed,
        timepoints=timepoints,
        quick=quick,
    )
    if experiment == "binary_common":
        settings["binary_output_regimes"] = BINARY_COMMON_REGIMES
    else:
        settings["phase_strengths"] = phase_strengths
    metadata = dict(arguments=settings, n_rows=count, result_fields=RESULT_FIELDS)
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2))


def run_continuous_replication(
    *,
    n: int,
    replication: int,
    seed: int,
    n_timepoints: int,
    output_regime: str,
    quick: bool,
    overlap_mixture: float | None = None,
    signal_detail: float = 0.0,
    include_dr: bool = False,
    dr_folds: int = 5,
    dr_density_floor: float = 0.01,
    dr_density_model: str = "conditional",
    dr_outcome_model: str = "krr",
    dr_bandwidth_grid=None,
) -> list[dict]:
    """Estimate the common-time dose response and score each fitted surface (Fig. 4)."""
    from .continuous_dr import DEFAULT_BANDWIDTHS, estimate_continuous_dr

    rough_scale = 0.09
    noise_scale = (
        rough_scale if output_regime == "rough_measurement" else rough_scale * np.sqrt(2.1225 / 2.5)
    )
    data = make_continuous_dose_data(
        n,
        n_timepoints=n_timepoints,
        n_evaluation_doses=21 if quick else 61,
        noise_scale=noise_scale,
        noise_structure=output_regime,
        seed=seed,
        overlap_mixture=overlap_mixture,
        signal_detail=signal_detail,
    )

    regularization_grid = QUICK_REGULARIZATION_GRID if quick else CONTINUOUS_REGULARIZATION_GRID
    validation_repeats = 1 if quick else 5

    common = dict(
        experiment="continuous",
        replication=replication,
        seed=seed,
        n=n,
        regime=f"nonlinear_dose_{output_regime}",
        target_status="exact_common_clock_surface",
    )
    rows = []

    def record(method, estimate, **settings):
        base = dict(common, method=method, **settings)
        errors = dict(
            integrated_surface_error=integrated_surface_error(
                estimate, data.target_surface, data.evaluation_doses, data.time
            ),
            sup_dose_l2_error=sup_dose_l2_error(estimate, data.target_surface, data.time),
            endpoint_contrast_error=contrast_error(estimate, data.target_surface, data.time),
        )
        rows.extend(_append_metric_rows(base, errors))

    adaptive = dict(
        output_operator_grid=("identity", "rbf", "covariance"),
        output_bandwidth_grid=(0.025, 0.08) if quick else (0.02, 0.04, 0.08, 0.16),
        output_shrinkage_grid=(0.1,) if quick else (0.05, 0.20),
        selection_rule="one_standard_error",
        preferred_output_operator="identity",
    )
    identity = dict(output_operator_grid=("identity",))
    for method, covariates, options in (
        ("KRR-treatment-only", np.zeros((n, 1)), identity),
        ("KRR-adjusted-identity", data.covariates, identity),
        ("KRR-adjusted-adaptive", data.covariates, adaptive),
    ):
        tuning = tune_causal_krr(
            data.treatment,
            covariates,
            data.outcomes,
            treatment_type="continuous",
            output_grid=data.time,
            regularization_grid=regularization_grid,
            validation_repeats=validation_repeats,
            seed=seed,
            **options,
        )
        settings = {
            key: tuning[key]
            for key in (
                "regularization",
                "treatment_bandwidth",
                "covariate_bandwidth",
                "output_operator",
                "output_bandwidth",
                "output_shrinkage",
            )
        }
        model = CausalKRR(treatment_type="continuous", **settings).fit(
            data.treatment, covariates, data.outcomes, output_grid=data.time
        )
        record(
            method,
            model.partial_mean(data.evaluation_doses),
            **settings,
            output_operator_scale=model.output_operator_scale_,
        )

    if include_dr:
        if overlap_mixture is None:
            raise ValueError("DR comparisons require an unclipped continuous-dose design.")
        estimates, diagnostics = estimate_continuous_dr(
            data.treatment,
            data.covariates,
            data.outcomes,
            data.evaluation_doses,
            data.time,
            seed=seed,
            mixture=overlap_mixture,
            folds=dr_folds,
            density_floor=dr_density_floor,
            density_model=dr_density_model,
            outcome_model=dr_outcome_model,
            regularization_grid=regularization_grid,
            validation_repeats=validation_repeats,
            candidates=DEFAULT_BANDWIDTHS if dr_bandwidth_grid is None else dr_bandwidth_grid,
        )
        for method, estimate in estimates.items():
            record(method, estimate, output_operator="identity")
            rows.extend(_append_metric_rows(dict(common, method=method, output_operator="identity"), diagnostics[method]))
    return rows
