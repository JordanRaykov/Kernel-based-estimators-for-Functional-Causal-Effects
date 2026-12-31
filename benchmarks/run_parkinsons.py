"""Common-time and Fisher–Rao estimates for the Parkinson@Home cohorts."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .estimators import CausalKRR, CausalKernelWeights, intrinsic_quotient_mean_at_dose, tune_causal_krr
from .geometry import align_srsf, curve_from_srsf, srsf_from_curve


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPOSITORY_ROOT / "data - PD@Home"
DEFAULT_OUTPUT_ROOT = REPOSITORY_ROOT / "results" / "parkinsons_updated"
TIME_GRID_HOURS = 0.25 * np.arange(91)  # elapsed hours; absolute origin unknown
OUTPUT_GRID = np.linspace(0.0, 1.0, 91)


# Original annotations distinguish PD with tremor, PD without tremor and controls.
TREMOR_GROUP_BY_ID = {
    "hbv012": 1, "hbv013": 1, "hbv017": 1, "hbv018": 1,
    "hbv022": 1, "hbv023": 1, "hbv038": 1, "hbv090": 1,
    "hbv002": 2, "hbv024": 2, "hbv043": 2, "hbv047": 2,
    "hbv051": 2, "hbv054": 2, "hbv063": 2, "hbv074": 2,
    "hbv072": 3, "hbv083": 3, "hbv084": 3, "hbv087": 3,
    "hbv091": 3, "hbv093": 3, "hbv099": 3, "hbv100": 3,
}


@dataclass(frozen=True)
class Comparison:
    name: str
    outcome_directory: str
    file_prefix: str
    treatment_definition: str


COMPARISONS = (
    Comparison("gait_pd_control", "patient curves gait", "mean_gait_energy_", "pd_control"),
    Comparison(
        "tremor_annotated",
        "patient curves tremor",
        "mean_conditional_tremor_given_nongait_",
        "annotated_tremor",
    ),
    Comparison(
        "tremor_pd_control",
        "patient curves tremor",
        "mean_conditional_tremor_given_nongait_",
        "pd_control",
    ),
)


def _participant_id(path: Path) -> str:
    return path.stem.split("_")[-1].strip().lower()


def _load_comparison(comparison: Comparison) -> dict[str, np.ndarray]:
    directory = DATA_ROOT / comparison.outcome_directory
    paths = sorted(directory.glob(f"{comparison.file_prefix}*.xlsx"))
    if not paths:
        raise FileNotFoundError(f"No outcome curves found in {directory}.")

    participant_ids = np.asarray([_participant_id(path) for path in paths])
    outcomes = np.vstack(
        [pd.read_excel(path, header=None).iloc[:, 0].to_numpy(dtype=float) for path in paths]
    )
    if outcomes.shape[1] != OUTPUT_GRID.size:
        raise ValueError(f"Expected {OUTPUT_GRID.size} time points; found {outcomes.shape[1]}.")

    metadata_path = DATA_ROOT / "Home_based_validation_excel_export_metadata.xlsx"
    metadata = pd.read_excel(metadata_path)
    metadata["Record Id"] = metadata["Record Id"].astype(str).str.strip().str.lower()
    metadata = metadata.drop_duplicates("Record Id").set_index("Record Id")
    selected = metadata.loc[participant_ids]

    if comparison.treatment_definition == "pd_control":
        treatment = selected["parkinson_diagnosis"].to_numpy(dtype=float)
    elif comparison.treatment_definition == "annotated_tremor":
        treatment = np.asarray([float(TREMOR_GROUP_BY_ID[item] == 1) for item in participant_ids])
    else:
        raise ValueError(f"Unknown treatment definition: {comparison.treatment_definition}")

    # Impute covariates by the pooled median before standardization.
    covariates = selected[["gender", "hours_awake"]].to_numpy(dtype=float)
    missing_hours = int(np.sum(~np.isfinite(covariates[:, 1])))
    for column in range(covariates.shape[1]):
        finite = np.isfinite(covariates[:, column])
        if not np.any(finite):
            raise ValueError(f"Covariate column {column} is entirely missing.")
        covariates[~finite, column] = float(np.median(covariates[finite, column]))
    covariates = StandardScaler().fit_transform(covariates)

    if not np.array_equal(np.unique(treatment), np.asarray([0.0, 1.0])):
        raise ValueError(f"{comparison.name} does not contain both binary groups.")

    return {
        "participant_ids": participant_ids,
        "outcomes": outcomes,
        "treatment": treatment,
        "covariates": covariates,
        "missing_hours_awake": np.asarray(missing_hours),
    }


def _tune(treatment, covariates, outcomes, seed, repeats, *, adaptive=False):
    return tune_causal_krr(
        treatment,
        covariates,
        outcomes,
        treatment_type="binary",
        output_grid=OUTPUT_GRID,
        regularization_grid=(1e-4, 1e-3, 1e-2, 1e-1),
        output_operator_grid=("identity", "rbf") if adaptive else ("identity",),
        output_bandwidth_grid=(None, 0.03, 0.06, 0.12) if adaptive else (None,),
        selection_rule="one_standard_error" if adaptive else "minimum",
        preferred_output_operator="identity" if adaptive else None,
        validation_fraction=0.25,
        validation_repeats=repeats,
        seed=seed,
        validation_weighting="treatment_balanced",
        validation_target="outcome_prediction",
    )


def _arm_means(treatment, covariates, outcomes, tuning):
    model = CausalKRR(
        tuning["regularization"],
        treatment_type="binary",
        treatment_bandwidth=tuning["treatment_bandwidth"],
        covariate_bandwidth=tuning["covariate_bandwidth"],
        output_operator=tuning["output_operator"],
        output_bandwidth=tuning["output_bandwidth"],
        output_shrinkage=tuning["output_shrinkage"],
    ).fit(treatment, covariates, outcomes, output_grid=OUTPUT_GRID)
    return model.partial_mean([0.0, 1.0])


def _jackknife_effect_se(treatment, covariates, outcomes, tuning):
    """Leave out one participant at a time with tuning and preprocessing fixed."""
    effects = []
    for omitted in range(treatment.size):
        keep = np.arange(treatment.size) != omitted
        mu0, mu1 = _arm_means(treatment[keep], covariates[keep], outcomes[keep], tuning)
        effects.append(mu1 - mu0)
    centered = np.asarray(effects) - np.mean(effects, axis=0)
    return np.sqrt((treatment.size - 1.0) / treatment.size * np.sum(centered**2, axis=0))


def _fit_phase_invariant_centers(treatment, covariates, outcomes, seed, repeats, options):
    """Tune the weights on smoothed SRSFs, then align the fitted centers."""
    smoothed = savgol_filter(outcomes, window_length=7, polyorder=3, axis=1, mode="interp")
    srsfs = np.vstack([srsf_from_curve(curve, OUTPUT_GRID) for curve in smoothed])
    tuning = _tune(treatment, covariates, srsfs, seed, repeats)
    weights_model = CausalKernelWeights(
        tuning["regularization"], "binary", tuning["treatment_bandwidth"], tuning["covariate_bandwidth"]
    ).fit(treatment, covariates)
    solver_options = dict(options, random_state=seed)
    results = [
        intrinsic_quotient_mean_at_dose(
            weights_model,
            arm,
            srsfs,
            OUTPUT_GRID,
            solver_options=solver_options,
        )
        for arm in (0.0, 1.0)
    ]
    between_center_alignment = align_srsf(
        results[0].mean,
        results[1].mean,
        OUTPUT_GRID,
        n_basis=options["n_basis"],
        n_starts=max(options["mean_starts"], 1),
        maxiter=options["alignment_maxiter"],
        coefficient_bound=options["coefficient_bound"],
        random_state=seed + 1000,
        retry_failed=True,
    )
    control_centered = curve_from_srsf(results[0].mean, OUTPUT_GRID, initial_value=0.0)
    treated_centered_aligned = curve_from_srsf(
        between_center_alignment.aligned, OUTPUT_GRID, initial_value=0.0
    )
    treated_centered_raw = curve_from_srsf(results[1].mean, OUTPUT_GRID, initial_value=0.0)
    raw_weight_sums = [float(np.sum(weights_model.weights(arm, normalize=False))) for arm in (0.0, 1.0)]
    return {
        "srsfs": srsfs,
        "tuning": tuning,
        "results": results,
        "between_center_alignment": between_center_alignment,
        "control_centered": control_centered,
        "treated_centered_raw": treated_centered_raw,
        "treated_centered_aligned": treated_centered_aligned,
        "raw_weight_sums": raw_weight_sums,
        "normalized_weights": [weights_model.weights(arm, normalize=True) for arm in (0.0, 1.0)],
        "solver_options": solver_options,
    }


def _ipw_daily_distribution(
    treatment: np.ndarray,
    covariates: np.ndarray,
    outcomes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    propensity_model = LogisticRegression(max_iter=2000).fit(covariates, treatment)
    propensity = propensity_model.predict_proba(covariates)[:, 1]
    # Clip fitted probabilities to limit extreme weights in the small cohorts.
    propensity = np.clip(propensity, 0.025, 0.975)
    daily_outcome = np.mean(outcomes, axis=1)
    treated = treatment == 1.0
    control = ~treated
    treated_weights = 1.0 / propensity[treated]
    control_weights = 1.0 / (1.0 - propensity[control])
    treated_weights /= np.sum(treated_weights)
    control_weights /= np.sum(control_weights)
    diagnostics = {
        "minimum_propensity": float(np.min(propensity)),
        "maximum_propensity": float(np.max(propensity)),
        "treated_effective_sample_size": float(1.0 / np.sum(treated_weights**2)),
        "control_effective_sample_size": float(1.0 / np.sum(control_weights**2)),
    }
    return (
        daily_outcome[treated],
        treated_weights,
        daily_outcome[control],
        control_weights,
        diagnostics,
    )


def _phase_diagnostics(phase_fit: dict[str, object]) -> dict[str, object]:
    """Record convergence and sensitivity to starting values in each group."""
    result = {
        "krr_fr_solver_options": phase_fit["solver_options"],
        "krr_fr_contrast": float(phase_fit["between_center_alignment"].distance),
        "krr_fr_between_center_alignment_converged": bool(phase_fit["between_center_alignment"].success),
    }
    for name, fit, weights in zip(
        ("control", "treated"), phase_fit["results"], phase_fit["normalized_weights"]
    ):
        prefix = f"krr_fr_{name}_"
        residual_scale = max(1.0, np.sqrt(np.trapezoid(fit.mean**2, OUTPUT_GRID)))
        diagnostics = {
            "converged": bool(fit.converged),
            "iterations": int(fit.iterations),
            "objective": float(fit.objective),
            "stop_reason": fit.stop_reason,
            "mean_residual": float(fit.mean_residual),
            "mean_residual_threshold": float(phase_fit["solver_options"]["tolerance"] * residual_scale),
            "representative_step": float(fit.quotient_step),
            "relative_objective_change": float(fit.relative_objective_change),
            "final_failed_alignments": int(fit.final_failed_alignments),
            "failed_alignments": int(fit.failed_alignments),
            "alignment_attempts": int(fit.alignment_attempts),
            "objective_history": list(fit.objective_history),
            "start_objectives": list(fit.start_objectives),
            "start_converged": list(fit.start_converged),
            "minimum_normalized_weight": float(np.min(weights)),
        }
        result.update({prefix + key: value for key, value in diagnostics.items()})
    return result


def _save_phase_state(phase_fit: dict[str, object], path: Path) -> None:
    arrays = {
        "time": OUTPUT_GRID,
        "srsfs": phase_fit["srsfs"],
        "between_center_gamma": phase_fit["between_center_alignment"].gamma,
    }
    for name, fit, weights in zip(
        ("control", "treated"), phase_fit["results"], phase_fit["normalized_weights"]
    ):
        arrays.update(
            {
                f"{name}_mean": fit.mean,
                f"{name}_weights": weights,
                f"{name}_alignment_coefficients": fit.alignment_coefficients,
                f"{name}_active_indices": fit.active_indices,
            }
        )
    np.savez_compressed(path, **arrays)


def run_comparison(comparison, output_root, seed, repeats, options):
    data = _load_comparison(comparison)
    treatment, covariates, outcomes = data["treatment"], data["covariates"], data["outcomes"]

    identity_tuning = _tune(treatment, covariates, outcomes, seed, repeats)
    adaptive_tuning = _tune(treatment, covariates, outcomes, seed, repeats, adaptive=True)
    identity_means = _arm_means(treatment, covariates, outcomes, identity_tuning)
    adaptive_means = _arm_means(treatment, covariates, outcomes, adaptive_tuning)
    identity_effect = identity_means[1] - identity_means[0]
    adaptive_effect = adaptive_means[1] - adaptive_means[0]
    jackknife_se = _jackknife_effect_se(treatment, covariates, outcomes, adaptive_tuning)
    phase_fit = _fit_phase_invariant_centers(
        treatment, covariates, outcomes, seed + 100, repeats, options
    )
    *_, overlap_diagnostics = _ipw_daily_distribution(treatment, covariates, outcomes)
    quotient_results = phase_fit["results"]
    between_center_alignment = phase_fit["between_center_alignment"]
    velocity = np.gradient(between_center_alignment.gamma, OUTPUT_GRID)

    pd.DataFrame(
        {
            "time_hours": TIME_GRID_HOURS,
            "krr_id_mu0": identity_means[0],
            "krr_id_mu1": identity_means[1],
            "krr_id_effect": identity_effect,
            "krr_ad_mu0": adaptive_means[0],
            "krr_ad_mu1": adaptive_means[1],
            "krr_ad_effect": adaptive_effect,
            "krr_ad_jackknife_se": jackknife_se,
            "krr_fr_control_srsf": quotient_results[0].mean,
            "krr_fr_treated_srsf_raw": quotient_results[1].mean,
            "krr_fr_treated_srsf_aligned": between_center_alignment.aligned,
            "krr_fr_control_centered": phase_fit["control_centered"],
            "krr_fr_treated_centered_raw": phase_fit["treated_centered_raw"],
            "krr_fr_treated_centered_aligned": phase_fit["treated_centered_aligned"],
            "krr_fr_between_center_gamma": between_center_alignment.gamma,
        }
    ).to_csv(output_root / f"{comparison.name}_curves.csv", index=False)

    pd.DataFrame(
        {
            "participant_id": data["participant_ids"],
            "treatment": treatment.astype(int),
            "daily_outcome": np.mean(outcomes, axis=1),
        }
    ).to_csv(output_root / f"{comparison.name}_participants.csv", index=False)

    summary: dict[str, object] = {
        "comparison": comparison.name,
        "n": int(treatment.size),
        "n_treated": int(np.sum(treatment == 1.0)),
        "n_control": int(np.sum(treatment == 0.0)),
        "missing_hours_awake_imputed": int(data["missing_hours_awake"]),
        "krr_id_tuning": identity_tuning,
        "krr_ad_tuning": adaptive_tuning,
        "krr_id_l2_contrast": float(np.sqrt(np.trapezoid(identity_effect**2, OUTPUT_GRID))),
        "krr_ad_l2_contrast": float(np.sqrt(np.trapezoid(adaptive_effect**2, OUTPUT_GRID))),
        "krr_ad_mean_contrast": float(np.mean(adaptive_effect)),
        "maximum_jackknife_se": float(np.max(jackknife_se)),
        "krr_fr_tuning": phase_fit["tuning"],
        "krr_fr_failed_alignments": int(
            quotient_results[0].failed_alignments
            + quotient_results[1].failed_alignments
            + int(not between_center_alignment.success)
        ),
        "krr_fr_alignment_attempts": int(
            quotient_results[0].alignment_attempts + quotient_results[1].alignment_attempts + 1
        ),
        "krr_fr_max_representative_step": float(max(result.quotient_step for result in quotient_results)),
        "krr_fr_max_relative_objective_change": float(
            max(result.relative_objective_change for result in quotient_results)
        ),
        "krr_fr_max_start_objective_spread": float(
            max(result.start_objective_spread for result in quotient_results)
        ),
        "krr_fr_raw_weight_sum_control": float(phase_fit["raw_weight_sums"][0]),
        "krr_fr_raw_weight_sum_treated": float(phase_fit["raw_weight_sums"][1]),
        "krr_fr_warp_coefficient_bound": options["coefficient_bound"],
        "krr_fr_update_relaxation": options["update_relaxation"],
        "krr_fr_between_center_min_velocity": float(velocity.min()),
        "krr_fr_between_center_max_velocity": float(velocity.max()),
        **overlap_diagnostics,
        **_phase_diagnostics(phase_fit),
    }
    _save_phase_state(phase_fit, output_root / f"{comparison.name}_phase_state.npz")
    print(
        f"{comparison.name}  n={treatment.size}  KRR-AD={adaptive_tuning['output_operator']}  "
        f"L2={summary['krr_ad_l2_contrast']:.4g}  Fisher–Rao={summary['krr_fr_contrast']:.4g}"
    )
    return summary


def run(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    *,
    validation_repeats: int = 10,
    seed: int = 20250305,
    phase_basis: int = 4,
    phase_mean_starts: int = 3,
    phase_maxiter: int = 200,
    phase_coefficient_bound: float = 0.75,
    phase_update_relaxation: float = 0.5,
) -> list[dict[str, object]]:
    """Fit the three clinical comparisons and save profiles and solver diagnostics."""
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    solver_options = {
        "solver": "monotone",
        "n_basis": phase_basis,
        "alignment_starts": 1,
        "mean_starts": phase_mean_starts,
        "maxiter": phase_maxiter,
        "alignment_maxiter": 60,
        "coefficient_bound": phase_coefficient_bound,
        "update_relaxation": phase_update_relaxation,
        "tolerance": 5e-4,
        "objective_tolerance": 1e-3,
    }
    summaries = [
        run_comparison(comparison, output_root, seed + index, validation_repeats, solver_options)
        for index, comparison in enumerate(COMPARISONS)
    ]
    (output_root / "parkinsons_summary.json").write_text(json.dumps(summaries, indent=2))
    return summaries
