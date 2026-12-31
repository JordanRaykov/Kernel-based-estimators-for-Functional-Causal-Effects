"""Common-time fits for the binary and two-peak experiments."""

import json
import numpy as np
from .phase_centered import curves_from_srsf
from .estimators import (
    CausalKRR,
    tune_causal_krr,
    tune_hilbert_aipw_regularization,
    hilbert_aipw_means,
    hilbert_global_frechet_dr_means,
    pointwise_ipw_means,
)

SOURCE_FILES = [
    "curve_fits.py",
    "phase_centered.py",
    "nonmonotone.py",
    "geometry.py",
    "estimators.py",
]
BINARY_COMMON_REGULARIZATION_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
QUICK_REGULARIZATION_GRID = (1e-3, 1e-2)
COMMON_METHODS = ["KRR-ID", "KRR-AD", "IPW (HT)", "Pointwise DR", "Hilbert DR-GATE"]


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def fit_record(fit):
    return dict(
        curve=fit.curve.tolist(),
        shape=fit.shape.tolist(),
        mean_warp=fit.mean_warp.tolist(),
        shape_risk=fit.risk,
        shape_converged=bool(fit.shape_converged),
        shape_histories=fit.shape_histories,
        selected_start=fit.selected_start,
        phase=fit.phase_info,
    )


def common_time_fits(data, seed, quick=False):
    t = data["time"]
    curves = curves_from_srsf(data["observed"], t)
    return fit_binary_curves(
        data["treatment"], data["covariates"], curves, t, seed, quick, (0.02, 0.98)
    )


def fit_binary_curves(x, v, y, t, seed, quick, propensity_bounds):
    """Fit the five common-time estimators using only observed data."""
    ridges = QUICK_REGULARIZATION_GRID if quick else BINARY_COMMON_REGULARIZATION_GRID
    tuning_args = dict(
        treatment_type="binary",
        output_grid=t,
        regularization_grid=ridges,
        validation_fraction=0.35,
        validation_repeats=1 if quick else 5,
        validation_target="partial_mean_ipw",
        seed=seed,
    )
    fits, tuning = {}, {}
    for name, extra in [
        ("KRR-ID", dict(output_operator_grid=("identity",))),
        (
            "KRR-AD",
            dict(
                output_operator_grid=("identity", "rbf", "covariance"),
                output_bandwidth_grid=(0.025, 0.08) if quick else (0.02, 0.04, 0.08, 0.16),
                output_shrinkage_grid=(0.1,) if quick else (0.05, 0.20),
                selection_rule="one_standard_error",
                preferred_output_operator="identity",
            ),
        ),
    ]:
        selected = tune_causal_krr(x, v, y, **tuning_args, **extra)
        model = CausalKRR(
            selected["regularization"],
            treatment_type="binary",
            **{
                k: selected[k]
                for k in [
                    "treatment_bandwidth",
                    "covariate_bandwidth",
                    "output_operator",
                    "output_bandwidth",
                    "output_shrinkage",
                ]
            },
        ).fit(x, v, y, output_grid=t)
        fits[name] = model.partial_mean(np.array([0.0, 1.0]))
        tuning[name] = dict(selected, output_operator_scale=model.output_operator_scale_)
    selected = tune_hilbert_aipw_regularization(
        x,
        v,
        y,
        regularization_grid=ridges,
        validation_fraction=0.35,
        validation_repeats=1 if quick else 5,
        seed=seed,
    )
    fits["Pointwise DR"] = hilbert_aipw_means(
        x, v, y, regularization=selected["regularization"], propensity_bounds=propensity_bounds
    )
    tuning["Pointwise DR"] = selected
    fits["IPW (HT)"] = pointwise_ipw_means(x, v, y, propensity_bounds=propensity_bounds)
    fits["Hilbert DR-GATE"] = hilbert_global_frechet_dr_means(
        x, v, y, propensity_bounds=propensity_bounds
    )
    if any(not np.isfinite(f).all() for f in fits.values()):
        raise ValueError("Nonfinite fit; the replication was not discarded.")
    return fits, tuning
