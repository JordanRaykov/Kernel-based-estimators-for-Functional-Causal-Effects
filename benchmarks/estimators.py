"""Kernel, weighting and doubly robust estimators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import pdist
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ShuffleSplit, StratifiedShuffleSplit

from .geometry import (
    QuotientMeanResult,
    l2_norm,
    weighted_quotient_mean,
)


def _as_2d(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return values.reshape(values.shape[0], -1)


def median_bandwidth(values: np.ndarray, minimum: float = 1e-3) -> float:
    values = _as_2d(values)
    if values.shape[0] < 2:
        return 1.0
    distances = pdist(values, metric="euclidean")
    positive = distances[distances > 0]
    if positive.size == 0:
        return 1.0
    return max(float(np.median(positive)), minimum)


def rbf_kernel(
    left: np.ndarray, right: np.ndarray, bandwidth: float
) -> np.ndarray:
    left = _as_2d(left)
    right = _as_2d(right)
    left_norm = np.sum(left**2, axis=1)[:, None]
    right_norm = np.sum(right**2, axis=1)[None, :]
    squared = np.maximum(left_norm + right_norm - 2.0 * left @ right.T, 0.0)
    return np.exp(-squared / (2.0 * bandwidth**2))


def treatment_kernel(
    left: np.ndarray,
    right: np.ndarray,
    *,
    treatment_type: str,
    bandwidth: float,
) -> np.ndarray:
    left = np.asarray(left, dtype=float).reshape(-1, 1)
    right = np.asarray(right, dtype=float).reshape(-1, 1)
    if treatment_type == "binary":
        return (left == right.T).astype(float)
    if treatment_type == "continuous":
        return rbf_kernel(left, right, bandwidth)
    raise ValueError("treatment_type must be 'binary' or 'continuous'.")


def _normalized_psd_operator(operator: np.ndarray) -> tuple[np.ndarray, float]:
    """Project to the PSD cone and normalize the largest eigenvalue to one."""
    operator = 0.5 * (np.asarray(operator, dtype=float) + operator.T)
    values, vectors = np.linalg.eigh(operator)
    values = np.clip(values, 0.0, None)
    scale = float(values[-1])
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError("The output operator has no positive spectral mass.")
    normalized = (vectors * (values / scale)) @ vectors.T
    return normalized, scale


@dataclass
class CausalKernelWeights:
    """Input-side partial-mean KRR weights from the manuscript."""

    regularization: float
    treatment_type: str
    treatment_bandwidth: float | None = None
    covariate_bandwidth: float | None = None

    def fit(self, treatment: np.ndarray, covariates: np.ndarray):
        self.treatment_ = np.asarray(treatment, dtype=float).reshape(-1)
        self.covariates_ = _as_2d(covariates)
        self.n_samples_ = self.treatment_.size
        if self.treatment_bandwidth is None:
            self.treatment_bandwidth_ = (
                1.0
                if self.treatment_type == "binary"
                else median_bandwidth(self.treatment_[:, None])
            )
        else:
            self.treatment_bandwidth_ = float(self.treatment_bandwidth)
        self.covariate_bandwidth_ = (
            median_bandwidth(self.covariates_)
            if self.covariate_bandwidth is None
            else float(self.covariate_bandwidth)
        )
        treatment_gram = treatment_kernel(
            self.treatment_,
            self.treatment_,
            treatment_type=self.treatment_type,
            bandwidth=self.treatment_bandwidth_,
        )
        covariate_gram = rbf_kernel(
            self.covariates_, self.covariates_, self.covariate_bandwidth_
        )
        # This partial covariate mean is invariant across treatment queries
        # for the fitted training sample.  Cache it once rather than repeating
        # the same O(n^2) kernel calculation for every dose batch.
        self.training_covariate_mean_ = np.mean(covariate_gram, axis=1)
        self.gram_ = treatment_gram * covariate_gram
        regularized = self.gram_ + (
            self.n_samples_ * self.regularization * np.eye(self.n_samples_)
        )
        self.cholesky_ = cho_factor(regularized, lower=True, check_finite=False)
        return self

    def partial_mean_kernel(
        self, dose: float, reference_covariates: np.ndarray | None = None
    ) -> np.ndarray:
        return self.partial_mean_kernels(
            np.asarray([dose]), reference_covariates
        )[0]

    def partial_mean_kernels(
        self,
        doses: np.ndarray,
        reference_covariates: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return all partial-mean query rows without repeating covariate work."""
        treatment_part = treatment_kernel(
            self.treatment_,
            np.asarray(doses, dtype=float).reshape(-1),
            treatment_type=self.treatment_type,
            bandwidth=self.treatment_bandwidth_,
        ).T
        if reference_covariates is None:
            covariate_part = self.training_covariate_mean_
        else:
            reference = _as_2d(reference_covariates)
            covariate_part = np.mean(
                rbf_kernel(
                    self.covariates_, reference, self.covariate_bandwidth_
                ),
                axis=1,
            )
        return treatment_part * covariate_part[None, :]

    def weights(
        self,
        dose: float,
        reference_covariates: np.ndarray | None = None,
        *,
        normalize: bool = False,
    ) -> np.ndarray:
        kernel_mean = self.partial_mean_kernel(dose, reference_covariates)
        weights = cho_solve(self.cholesky_, kernel_mean, check_finite=False)
        if normalize:
            total = float(np.sum(weights))
            if total <= 1e-10:
                raise ValueError(
                    f"Unstable constant reproduction at dose {dose}: sum={total:.3g}."
                )
            weights = weights / total
        return weights

    def weights_many(
        self,
        doses: np.ndarray,
        reference_covariates: np.ndarray | None = None,
        *,
        normalize: bool = False,
    ) -> np.ndarray:
        kernels = self.partial_mean_kernels(doses, reference_covariates)
        weights = cho_solve(
            self.cholesky_, kernels.T, check_finite=False
        ).T
        if normalize:
            totals = np.sum(weights, axis=1)
            if np.any(totals <= 1e-10):
                bad = float(np.min(totals))
                raise ValueError(
                    "Unstable constant reproduction across doses: "
                    f"minimum sum={bad:.3g}."
                )
            weights = weights / totals[:, None]
        return weights


class CausalKRR:
    """Hilbert-output causal KRR with optional smooth output operator."""

    def __init__(
        self,
        regularization: float,
        *,
        treatment_type: str,
        treatment_bandwidth: float | None = None,
        covariate_bandwidth: float | None = None,
        output_operator: str | None = None,
        output_bandwidth: float | None = None,
        output_shrinkage: float = 0.1,
        normalize_output_operator: bool = True,
    ):
        self.regularization = float(regularization)
        self.treatment_type = treatment_type
        self.treatment_bandwidth = treatment_bandwidth
        self.covariate_bandwidth = covariate_bandwidth
        self.output_bandwidth = output_bandwidth
        self.output_operator = (
            ("rbf" if output_bandwidth is not None else "identity")
            if output_operator is None
            else output_operator
        )
        self.output_shrinkage = float(output_shrinkage)
        self.normalize_output_operator = bool(normalize_output_operator)

    def fit(
        self,
        treatment: np.ndarray,
        covariates: np.ndarray,
        outcomes: np.ndarray,
        *,
        output_grid: np.ndarray | None = None,
    ):
        self.outcomes_ = _as_2d(outcomes)
        self.weights_model_ = CausalKernelWeights(
            self.regularization,
            self.treatment_type,
            self.treatment_bandwidth,
            self.covariate_bandwidth,
        ).fit(treatment, covariates)
        self.treatment_bandwidth_ = self.weights_model_.treatment_bandwidth_
        self.covariate_bandwidth_ = self.weights_model_.covariate_bandwidth_
        self.output_grid_ = (
            np.linspace(0.0, 1.0, self.outcomes_.shape[1])
            if output_grid is None
            else np.asarray(output_grid, dtype=float)
        )
        if self.output_operator == "identity":
            self.coefficients_ = cho_solve(
                self.weights_model_.cholesky_, self.outcomes_, check_finite=False
            )
            self.output_operator_ = None
            self.output_operator_scale_ = 1.0
            return self

        if self.output_operator == "rbf":
            if self.output_bandwidth is None:
                raise ValueError("An RBF output operator requires output_bandwidth.")
            output_operator = rbf_kernel(
                self.output_grid_[:, None],
                self.output_grid_[:, None],
                float(self.output_bandwidth),
            )
        elif self.output_operator == "covariance":
            if not 0.0 <= self.output_shrinkage <= 1.0:
                raise ValueError("output_shrinkage must lie in [0, 1].")
            centered = self.outcomes_ - np.mean(self.outcomes_, axis=0)
            denominator = max(self.outcomes_.shape[0] - 1, 1)
            empirical = centered.T @ centered / denominator
            average_variance = float(np.trace(empirical) / empirical.shape[0])
            output_operator = (
                (1.0 - self.output_shrinkage) * empirical
                + self.output_shrinkage
                * average_variance
                * np.eye(empirical.shape[0])
            )
        else:
            raise ValueError(
                "output_operator must be 'identity', 'rbf', or 'covariance'."
            )

        if self.normalize_output_operator:
            self.output_operator_, self.output_operator_scale_ = (
                _normalized_psd_operator(output_operator)
            )
        else:
            self.output_operator_ = output_operator
            self.output_operator_scale_ = 1.0
        input_values, input_vectors = np.linalg.eigh(self.weights_model_.gram_)
        output_values, output_vectors = np.linalg.eigh(self.output_operator_)
        input_values = np.clip(input_values, 0.0, None)
        output_values = np.clip(output_values, 0.0, None)
        transformed_y = input_vectors.T @ self.outcomes_ @ output_vectors
        denominator = (
            input_values[:, None] * output_values[None, :]
            + self.outcomes_.shape[0] * self.regularization
        )
        transformed_coefficients = transformed_y / denominator
        self.coefficients_ = (
            input_vectors @ transformed_coefficients @ output_vectors.T
        )
        return self

    def _predict_from_kernel(self, query_kernel: np.ndarray) -> np.ndarray:
        prediction = query_kernel @ self.coefficients_
        if self.output_operator_ is not None:
            prediction = prediction @ self.output_operator_
        return prediction

    def conditional(
        self,
        treatment: np.ndarray,
        covariates: np.ndarray,
    ) -> np.ndarray:
        treatment = np.asarray(treatment, dtype=float).reshape(-1)
        covariates = _as_2d(covariates)
        treatment_part = treatment_kernel(
            treatment,
            self.weights_model_.treatment_,
            treatment_type=self.treatment_type,
            bandwidth=self.treatment_bandwidth_,
        )
        covariate_part = rbf_kernel(
            covariates,
            self.weights_model_.covariates_,
            self.covariate_bandwidth_,
        )
        return self._predict_from_kernel(treatment_part * covariate_part)

    def partial_mean(
        self,
        doses: np.ndarray,
        reference_covariates: np.ndarray | None = None,
        *,
        normalize: bool = False,
    ) -> np.ndarray:
        doses = np.asarray(doses, dtype=float).reshape(-1)
        if normalize:
            weights = self.weights_model_.weights_many(
                doses, reference_covariates, normalize=True
            )
            return weights @ self.outcomes_
        kernels = self.weights_model_.partial_mean_kernels(
            doses, reference_covariates
        )
        return self._predict_from_kernel(kernels)


def _select_tuning_candidate(
    candidates: list[dict[str, float | str | None]],
    *,
    selection_rule: str,
    preferred_output_operator: str | None,
) -> dict[str, float | str | None]:
    """Prefer the specified operator within one standard error of the minimum validation loss."""
    if not candidates:
        raise ValueError("At least one tuning candidate is required.")
    if selection_rule not in {"minimum", "one_standard_error"}:
        raise ValueError(
            "selection_rule must be 'minimum' or 'one_standard_error'."
        )

    minimum = min(candidates, key=lambda item: float(item["validation_score"]))
    minimum_score = float(minimum["validation_score"])
    threshold = minimum_score
    selected = minimum
    if selection_rule == "one_standard_error":
        if preferred_output_operator is None:
            raise ValueError(
                "one_standard_error selection requires a preferred output operator."
            )
        preferred = [
            item
            for item in candidates
            if item["output_operator"] == preferred_output_operator
        ]
        if not preferred:
            raise ValueError(
                "The preferred output operator is absent from the tuning grid."
            )
        threshold += float(minimum["validation_score_se"])
        preferred_best = min(
            preferred, key=lambda item: float(item["validation_score"])
        )
        if float(preferred_best["validation_score"]) <= threshold + 1e-15:
            selected = preferred_best

    selected = dict(selected)
    selected["selection_rule"] = selection_rule
    selected["preferred_output_operator"] = preferred_output_operator
    selected["minimum_validation_score"] = minimum_score
    selected["selection_threshold"] = threshold
    selected["validation_score_gap_from_min"] = (
        float(selected["validation_score"]) - minimum_score
    )
    return selected


def tune_causal_krr(
    treatment: np.ndarray,
    covariates: np.ndarray,
    outcomes: np.ndarray,
    *,
    treatment_type: str,
    output_grid: np.ndarray,
    regularization_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1),
    output_bandwidth_grid: tuple[float | None, ...] = (None,),
    output_operator_grid: tuple[str, ...] | None = None,
    output_shrinkage_grid: tuple[float, ...] = (0.1,),
    validation_fraction: float = 0.2,
    validation_repeats: int = 3,
    validation_weighting: str = "observed",
    validation_target: str = "outcome_prediction",
    selection_rule: str = "minimum",
    preferred_output_operator: str | None = None,
    seed: int = 0,
) -> dict[str, float | str | None]:
    """Select the ridge penalty and output operator by held-out validation."""
    treatment = np.asarray(treatment)
    covariates = _as_2d(covariates)
    outcomes = _as_2d(outcomes)
    if validation_weighting not in {"observed", "treatment_balanced"}:
        raise ValueError(
            "validation_weighting must be 'observed' or 'treatment_balanced'."
        )
    if validation_weighting == "treatment_balanced" and treatment_type != "binary":
        raise ValueError("Treatment-balanced validation is defined only for binary data.")
    if validation_target not in {"outcome_prediction", "partial_mean_ipw"}:
        raise ValueError(
            "validation_target must be 'outcome_prediction' or 'partial_mean_ipw'."
        )
    if validation_target == "partial_mean_ipw" and treatment_type != "binary":
        raise ValueError("IPW partial-mean validation requires binary treatment.")
    if validation_repeats < 1:
        raise ValueError("validation_repeats must be positive.")

    if output_operator_grid is None:
        inferred = []
        if any(value is None for value in output_bandwidth_grid):
            inferred.append("identity")
        if any(value is not None for value in output_bandwidth_grid):
            inferred.append("rbf")
        output_operator_grid = tuple(inferred)
    invalid = set(output_operator_grid) - {"identity", "rbf", "covariance"}
    if invalid:
        raise ValueError(f"Unknown output operators: {sorted(invalid)}")
    rbf_bandwidths = tuple(
        float(value) for value in output_bandwidth_grid if value is not None
    )
    output_candidates: list[tuple[str, float | None, float]] = []
    if "identity" in output_operator_grid:
        output_candidates.append(("identity", None, 0.0))
    if "rbf" in output_operator_grid:
        if not rbf_bandwidths:
            raise ValueError("RBF tuning requires at least one output bandwidth.")
        output_candidates.extend(
            ("rbf", value, 0.0) for value in rbf_bandwidths
        )
    if "covariance" in output_operator_grid:
        output_candidates.extend(
            ("covariance", None, float(value))
            for value in output_shrinkage_grid
        )

    if treatment_type == "binary":
        splitter = StratifiedShuffleSplit(
            n_splits=validation_repeats,
            test_size=validation_fraction,
            random_state=seed,
        )
        splits = list(splitter.split(covariates, treatment))
    else:
        # Balance every repeated holdout across the observed dose range.  A
        # purely random split can contain very few tail doses at the sample
        # sizes used in the continuous-treatment experiment, making the
        # selected treatment bandwidth and ridge penalty needlessly unstable.
        n_bins = min(5, max(2, treatment.size // 10))
        quantile_edges = np.unique(
            np.quantile(treatment, np.linspace(0.0, 1.0, n_bins + 1))
        )
        dose_strata = np.digitize(treatment, quantile_edges[1:-1])
        _, stratum_counts = np.unique(dose_strata, return_counts=True)
        validation_size = int(np.ceil(validation_fraction * treatment.size))
        training_size = treatment.size - validation_size
        can_stratify = (
            stratum_counts.size >= 2
            and int(np.min(stratum_counts)) >= 2
            and validation_size >= stratum_counts.size
            and training_size >= stratum_counts.size
        )
        if can_stratify:
            splitter = StratifiedShuffleSplit(
                n_splits=validation_repeats,
                test_size=validation_fraction,
                random_state=seed,
            )
            splits = list(splitter.split(covariates, dose_strata))
        else:
            splitter = ShuffleSplit(
                n_splits=validation_repeats,
                test_size=validation_fraction,
                random_state=seed,
            )
            splits = list(splitter.split(covariates))

    evaluated_candidates: list[dict[str, float | str | None]] = []
    for regularization in regularization_grid:
        for (
            output_operator,
            output_bandwidth,
            output_shrinkage,
        ) in output_candidates:
            split_scores = []
            for training, validation in splits:
                treatment_bandwidth = (
                    1.0
                    if treatment_type == "binary"
                    else median_bandwidth(treatment[training, None])
                )
                covariate_bandwidth = median_bandwidth(covariates[training])
                model = CausalKRR(
                    regularization,
                    treatment_type=treatment_type,
                    treatment_bandwidth=treatment_bandwidth,
                    covariate_bandwidth=covariate_bandwidth,
                    output_operator=output_operator,
                    output_bandwidth=output_bandwidth,
                    output_shrinkage=output_shrinkage,
                ).fit(
                    treatment[training],
                    covariates[training],
                    outcomes[training],
                    output_grid=output_grid,
                )
                if validation_target == "partial_mean_ipw":
                    propensity_model = LogisticRegression(max_iter=1000).fit(
                        covariates[training], treatment[training]
                    )
                    validation_propensity = propensity_model.predict_proba(
                        covariates[validation]
                    )[:, 1]
                    validation_target_values = self_normalized_ipw_means(
                        treatment[validation],
                        covariates[validation],
                        outcomes[validation],
                        propensity=validation_propensity,
                    )
                    prediction = model.partial_mean(
                        np.asarray([0.0, 1.0]),
                        reference_covariates=covariates[validation],
                    )
                    score = float(
                        np.mean((prediction - validation_target_values) ** 2)
                    )
                else:
                    prediction = model.conditional(
                        treatment[validation], covariates[validation]
                    )
                    sample_losses = np.mean(
                        (prediction - outcomes[validation]) ** 2, axis=1
                    )
                    if validation_weighting == "treatment_balanced":
                        score = 0.5 * sum(
                            float(
                                np.mean(
                                    sample_losses[
                                        treatment[validation] == arm
                                    ]
                                )
                            )
                            for arm in (0.0, 1.0)
                        )
                    else:
                        score = float(np.mean(sample_losses))
                split_scores.append(score)
            score = float(np.mean(split_scores))
            score_sd = (
                float(np.std(split_scores, ddof=1))
                if len(split_scores) > 1
                else 0.0
            )
            candidate = {
                "regularization": float(regularization),
                "output_operator": output_operator,
                "output_bandwidth": output_bandwidth,
                "output_shrinkage": output_shrinkage,
                "validation_score": score,
                "validation_score_sd": score_sd,
                "validation_score_se": score_sd / np.sqrt(len(split_scores)),
                "validation_target": validation_target,
            }
            evaluated_candidates.append(candidate)
    selected = _select_tuning_candidate(
        evaluated_candidates,
        selection_rule=selection_rule,
        preferred_output_operator=preferred_output_operator,
    )
    selected["treatment_bandwidth"] = (
        1.0
        if treatment_type == "binary"
        else median_bandwidth(treatment[:, None])
    )
    selected["covariate_bandwidth"] = median_bandwidth(covariates)
    return selected


def tune_hilbert_aipw_regularization(
    treatment: np.ndarray,
    covariates: np.ndarray,
    outcomes: np.ndarray,
    *,
    regularization_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1),
    validation_fraction: float = 0.35,
    validation_repeats: int = 5,
    seed: int = 0,
) -> dict[str, float]:
    """Tune the AIPW outcome regression by averaging held-out prediction errors across arms."""
    treatment = np.asarray(treatment, dtype=float).reshape(-1)
    covariates = _as_2d(covariates)
    outcomes = _as_2d(outcomes)
    if validation_repeats < 1:
        raise ValueError("validation_repeats must be positive.")
    splitter = StratifiedShuffleSplit(
        n_splits=validation_repeats,
        test_size=validation_fraction,
        random_state=seed,
    )
    splits = list(splitter.split(covariates, treatment))
    candidates = []
    for regularization in regularization_grid:
        split_scores = []
        for training, validation in splits:
            bandwidth = median_bandwidth(covariates[training])
            arm_losses = []
            for arm in (0.0, 1.0):
                arm_training = training[treatment[training] == arm]
                arm_validation = validation[treatment[validation] == arm]
                gram = rbf_kernel(
                    covariates[arm_training],
                    covariates[arm_training],
                    bandwidth,
                )
                factor = cho_factor(
                    gram
                    + regularization
                    * arm_training.size
                    * np.eye(arm_training.size),
                    lower=True,
                    check_finite=False,
                )
                coefficients = cho_solve(
                    factor, outcomes[arm_training], check_finite=False
                )
                prediction = rbf_kernel(
                    covariates[arm_validation],
                    covariates[arm_training],
                    bandwidth,
                ) @ coefficients
                arm_losses.append(
                    float(
                        np.mean(
                            (prediction - outcomes[arm_validation]) ** 2
                        )
                    )
                )
            split_scores.append(float(np.mean(arm_losses)))
        split_scores = np.asarray(split_scores, dtype=float)
        score_sd = (
            float(np.std(split_scores, ddof=1))
            if split_scores.size > 1
            else 0.0
        )
        candidates.append(
            {
                "regularization": float(regularization),
                "validation_score": float(np.mean(split_scores)),
                "validation_score_sd": score_sd,
                "validation_score_se": score_sd / np.sqrt(split_scores.size),
            }
        )
    return min(candidates, key=lambda item: item["validation_score"])


def self_normalized_ipw_means(
    treatment: np.ndarray,
    covariates: np.ndarray,
    outcomes: np.ndarray,
    *,
    propensity: np.ndarray | None = None,
) -> np.ndarray:
    treatment = np.asarray(treatment, dtype=float).reshape(-1)
    outcomes = _as_2d(outcomes)
    if propensity is None:
        model = LogisticRegression(max_iter=1000).fit(_as_2d(covariates), treatment)
        propensity = model.predict_proba(_as_2d(covariates))[:, 1]
    propensity = np.clip(np.asarray(propensity, dtype=float), 0.025, 0.975)
    means = []
    for arm in (0.0, 1.0):
        arm_probability = propensity if arm == 1.0 else 1.0 - propensity
        weights = (treatment == arm).astype(float) / arm_probability
        weights /= np.sum(weights)
        means.append(weights @ outcomes)
    return np.asarray(means)


def pointwise_ipw_means(
    treatment: np.ndarray,
    covariates: np.ndarray,
    outcomes: np.ndarray,
    *,
    propensity: np.ndarray | None = None,
    propensity_bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    """Coordinatewise Horvitz-Thompson potential-outcome means."""
    treatment = np.asarray(treatment, dtype=float).reshape(-1)
    covariates = _as_2d(covariates)
    outcomes = _as_2d(outcomes)
    if propensity is None:
        model = LogisticRegression(penalty=None, max_iter=1000).fit(
            covariates, treatment
        )
        propensity = model.predict_proba(covariates)[:, 1]
    propensity = np.asarray(propensity, dtype=float)
    if propensity_bounds is not None:
        lower, upper = propensity_bounds
        if not 0.0 < lower < upper < 1.0:
            raise ValueError("propensity_bounds must satisfy 0 < lower < upper < 1.")
        propensity = np.clip(propensity, lower, upper)

    means = []
    for arm in (0.0, 1.0):
        arm_probability = propensity if arm == 1.0 else 1.0 - propensity
        weights = (treatment == arm).astype(float) / arm_probability
        means.append(np.mean(weights[:, None] * outcomes, axis=0))
    return np.asarray(means)


def hilbert_geodesic_ipw_means(
    treatment: np.ndarray,
    covariates: np.ndarray,
    outcomes: np.ndarray,
    *,
    propensity: np.ndarray | None = None,
    propensity_bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    """Kurisu et al.'s reference-point geodesic IPW endpoints in Hilbert space."""
    treatment = np.asarray(treatment, dtype=float).reshape(-1)
    covariates = _as_2d(covariates)
    outcomes = _as_2d(outcomes)
    if propensity is None:
        propensity_model = LogisticRegression(penalty=None, max_iter=1000).fit(
            covariates, treatment
        )
        propensity = propensity_model.predict_proba(covariates)[:, 1]
    propensity = np.asarray(propensity, dtype=float)
    if propensity_bounds is not None:
        lower, upper = propensity_bounds
        if not 0.0 < lower < upper < 1.0:
            raise ValueError("propensity_bounds must satisfy 0 < lower < upper < 1.")
        propensity = np.clip(propensity, lower, upper)

    reference = np.mean(outcomes, axis=0)
    means = []
    for arm in (0.0, 1.0):
        arm_probability = propensity if arm == 1.0 else 1.0 - propensity
        geodesic_scale = (treatment == arm).astype(float) / arm_probability
        pseudo_outcomes = reference + geodesic_scale[:, None] * (
            outcomes - reference
        )
        means.append(np.mean(pseudo_outcomes, axis=0))
    return np.asarray(means)


def hilbert_aipw_means(
    treatment: np.ndarray,
    covariates: np.ndarray,
    outcomes: np.ndarray,
    *,
    regularization: float = 1e-2,
    propensity_bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    """Coordinatewise AIPW endpoints with arm-specific KRR nuisances."""
    treatment = np.asarray(treatment, dtype=float).reshape(-1)
    covariates = _as_2d(covariates)
    outcomes = _as_2d(outcomes)
    propensity_model = LogisticRegression(penalty=None, max_iter=1000).fit(
        covariates, treatment
    )
    propensity = propensity_model.predict_proba(covariates)[:, 1]
    if propensity_bounds is not None:
        lower, upper = propensity_bounds
        if not 0.0 < lower < upper < 1.0:
            raise ValueError("propensity_bounds must satisfy 0 < lower < upper < 1.")
        propensity = np.clip(propensity, lower, upper)
    bandwidth = median_bandwidth(covariates)
    nuisance_predictions = []
    for arm in (0.0, 1.0):
        indices = treatment == arm
        gram = rbf_kernel(covariates[indices], covariates[indices], bandwidth)
        factor = cho_factor(
            gram + regularization * np.sum(indices) * np.eye(np.sum(indices)),
            lower=True,
            check_finite=False,
        )
        coefficients = cho_solve(factor, outcomes[indices], check_finite=False)
        nuisance_predictions.append(
            rbf_kernel(covariates, covariates[indices], bandwidth) @ coefficients
        )
    m0, m1 = nuisance_predictions
    pseudo0 = m0 + ((1.0 - treatment) / (1.0 - propensity))[:, None] * (
        outcomes - m0
    )
    pseudo1 = m1 + (treatment / propensity)[:, None] * (outcomes - m1)
    return np.stack([np.mean(pseudo0, axis=0), np.mean(pseudo1, axis=0)])


def _hilbert_global_frechet_predictions(
    treatment: np.ndarray,
    covariates: np.ndarray,
    outcomes: np.ndarray,
    covariance_ridge: float,
    moment_scope: str = "arm",
) -> list[np.ndarray]:
    """Fit global Fréchet regression using arm-specific or full-sample moments.

    The weighted mean minimizes the loss only when the sum of the weights is positive."""
    if moment_scope not in {"arm", "published"}:
        raise ValueError("moment_scope must be 'arm' or 'published'.")

    nuisance_predictions = []
    for arm in (0.0, 1.0):
        indices = treatment == arm
        moment_covariates = (
            covariates if moment_scope == "published" else covariates[indices]
        )
        center = np.mean(moment_covariates, axis=0)
        centered_moments = moment_covariates - center
        covariance = (
            centered_moments.T @ centered_moments / moment_covariates.shape[0]
        )
        covariance += covariance_ridge * np.eye(covariance.shape[0])
        try:
            inverse_covariance = np.linalg.inv(covariance)
        except np.linalg.LinAlgError as error:
            raise ValueError(
                f"The {moment_scope} covariate covariance is singular; use an "
                "explicit positive covariance_ridge."
            ) from error

        arm_outcomes = outcomes[indices]
        centered_arm = covariates[indices] - center
        query_centered = covariates - center
        global_weights = (
            1.0
            + query_centered
            @ inverse_covariance
            @ centered_arm.T
        )
        weight_sums = np.sum(global_weights, axis=1)
        if np.any(weight_sums <= 1e-10):
            raise ValueError(
                "The Hilbert global Frechet objective is not coercive at one "
                "or more query points; its arm-specific weights do not have a "
                "positive sum."
            )
        nuisance_predictions.append(
            (global_weights @ arm_outcomes) / weight_sums[:, None]
        )
    return nuisance_predictions


def hilbert_global_frechet_or_means(
    treatment: np.ndarray,
    covariates: np.ndarray,
    outcomes: np.ndarray,
    *,
    covariance_ridge: float = 0.0,
    moment_scope: str = "arm",
) -> np.ndarray:
    """Global-Frechet outcome-regression endpoints in Hilbert space."""
    treatment = np.asarray(treatment, dtype=float).reshape(-1)
    covariates = _as_2d(covariates)
    outcomes = _as_2d(outcomes)
    predictions = _hilbert_global_frechet_predictions(
        treatment, covariates, outcomes, covariance_ridge, moment_scope
    )
    return np.stack([np.mean(prediction, axis=0) for prediction in predictions])


def hilbert_global_frechet_dr_means(
    treatment: np.ndarray,
    covariates: np.ndarray,
    outcomes: np.ndarray,
    *,
    covariance_ridge: float = 0.0,
    propensity_bounds: tuple[float, float] | None = None,
    moment_scope: str = "arm",
) -> np.ndarray:
    """Hilbert-space DR-GATE without cross-fitting.

    The default uses arm-specific moments. The published option uses the full-sample
    convention in Kurisu et al., arXiv:2406.19604v3, equation (3.7)."""
    treatment = np.asarray(treatment, dtype=float).reshape(-1)
    covariates = _as_2d(covariates)
    outcomes = _as_2d(outcomes)
    propensity_model = LogisticRegression(penalty=None, max_iter=1000).fit(
        covariates, treatment
    )
    propensity = propensity_model.predict_proba(covariates)[:, 1]
    if propensity_bounds is not None:
        lower, upper = propensity_bounds
        if not 0.0 < lower < upper < 1.0:
            raise ValueError("propensity_bounds must satisfy 0 < lower < upper < 1.")
        propensity = np.clip(propensity, lower, upper)
    nuisance_predictions = _hilbert_global_frechet_predictions(
        treatment, covariates, outcomes, covariance_ridge, moment_scope
    )

    m0, m1 = nuisance_predictions
    pseudo0 = m0 + ((1.0 - treatment) / (1.0 - propensity))[:, None] * (
        outcomes - m0
    )
    pseudo1 = m1 + (treatment / propensity)[:, None] * (outcomes - m1)
    return np.stack([np.mean(pseudo0, axis=0), np.mean(pseudo1, axis=0)])


@dataclass(frozen=True)
class RadialQuotientGauge:
    """Observed radial coordinates in treatment-specific quotient gauges."""

    unit_directions: np.ndarray
    observed_scales: np.ndarray
    template_results: tuple[QuotientMeanResult, ...]
    failed_subject_alignments: int
    subject_alignment_attempts: int
    max_projection_residual: float


@dataclass(frozen=True)
class KurisuRadialDRScales:
    """Phase-invariant radial coordinates from Kurisu's DR construction."""

    endpoint_scales: np.ndarray
    nuisance_method: str
    local_bandwidths: tuple[float, ...]
    geodesic_extrapolation_failures: int
    minimum_pseudo_scale: float
    maximum_inverse_propensity: float
    conditional_nuisance_argmins: int
    geodesic_pseudo_outcomes: int
    final_frechet_argmins: int


@dataclass(frozen=True)
class KurisuQuotientDRResult:
    """Endpoints and auditable operations for radial quotient DR-GATE."""

    endpoints: np.ndarray
    endpoint_results: tuple[QuotientMeanResult, ...]
    nuisance_method: str
    local_bandwidths: tuple[float, ...]
    geodesic_extrapolation_failures: int
    minimum_pseudo_scale: float
    maximum_inverse_propensity: float
    conditional_nuisance_argmins: int
    geodesic_pseudo_outcomes: int
    final_frechet_argmins: int


def prepare_radial_quotient_gauge(
    treatment: np.ndarray,
    outcomes: np.ndarray,
    time: np.ndarray,
    *,
    solver_options: dict | None = None,
) -> RadialQuotientGauge:
    """Choose a representative for each arm in the radial model.

    Warping preserves the SRSF norm, which gives the exact radial coordinate here."""
    treatment = np.asarray(treatment, dtype=float).reshape(-1)
    outcomes = _as_2d(outcomes)
    time = np.asarray(time, dtype=float)
    if treatment.size != outcomes.shape[0]:
        raise ValueError("treatment and outcomes have incompatible shapes.")
    options = {} if solver_options is None else dict(solver_options)
    rng = np.random.default_rng(options.pop("random_state", None))
    template_results = []
    unit_directions = []
    observed_scales = np.empty(treatment.size)

    for arm in (0.0, 1.0):
        indices = np.flatnonzero(treatment == arm)
        if indices.size < 2:
            raise ValueError("Each treatment arm needs at least two observations.")
        template = weighted_quotient_mean(
            outcomes[indices],
            np.ones(indices.size),
            time,
            random_state=rng,
            **options,
        )
        representative_norm = l2_norm(template.mean, time)
        if not np.isfinite(representative_norm) or representative_norm <= 1e-10:
            raise ValueError("The observed arm gauge has zero norm.")
        unit = template.mean / representative_norm
        template_results.append(template)
        unit_directions.append(unit)
        for index in indices:
            observed_scales[index] = l2_norm(outcomes[index], time)

    return RadialQuotientGauge(
        unit_directions=np.asarray(unit_directions),
        observed_scales=observed_scales,
        template_results=(template_results[0], template_results[1]),
        failed_subject_alignments=0,
        subject_alignment_attempts=0,
        max_projection_residual=0.0,
    )


def _radial_global_frechet_predictions(
    treatment: np.ndarray,
    covariates: np.ndarray,
    observed_scales: np.ndarray,
    *,
    covariance_ridge: float,
    moment_scope: str,
) -> list[np.ndarray]:
    """Global Fréchet nuisance centers reduced to radial coordinates."""
    if moment_scope not in {"arm", "published"}:
        raise ValueError("moment_scope must be 'arm' or 'published'.")
    predictions = []
    for arm in (0.0, 1.0):
        indices = treatment == arm
        if np.sum(indices) <= covariates.shape[1] + 1:
            raise ValueError("Too few arm observations for global Frechet regression.")
        moments = covariates[indices] if moment_scope == "arm" else covariates
        center = np.mean(moments, axis=0)
        centered_moments = moments - center
        covariance = centered_moments.T @ centered_moments / moments.shape[0]
        covariance += covariance_ridge * np.eye(covariance.shape[0])
        inverse_covariance = np.linalg.pinv(covariance)
        weights = (
            1.0
            + (covariates - center)
            @ inverse_covariance
            @ (covariates[indices] - center).T
        )
        totals = np.sum(weights, axis=1)
        if np.any(totals <= 1e-10):
            raise ValueError(
                "The global Frechet nuisance objective is noncoercive for "
                f"moment_scope='{moment_scope}'."
            )
        predictions.append(
            (weights @ observed_scales[indices]) / totals
        )
    return predictions


def _radial_local_frechet_predictions(
    treatment: np.ndarray,
    covariates: np.ndarray,
    observed_scales: np.ndarray,
    *,
    bandwidth_scale: float,
    local_ridge: float,
) -> tuple[list[np.ndarray], tuple[float, float]]:
    """Multivariate local-linear Fréchet predictions on a radial quotient."""
    predictions = []
    bandwidths = []
    dimension = covariates.shape[1]
    for arm in (0.0, 1.0):
        indices = treatment == arm
        arm_covariates = covariates[indices]
        arm_scales = observed_scales[indices]
        if arm_covariates.shape[0] <= dimension + 1:
            raise ValueError("Too few arm observations for local Frechet regression.")
        bandwidth = max(
            bandwidth_scale
            * median_bandwidth(arm_covariates)
            * arm_covariates.shape[0] ** (-1.0 / (dimension + 4.0)),
            1e-3,
        )
        bandwidths.append(float(bandwidth))
        arm_predictions = np.empty(treatment.size)
        for query_index, query in enumerate(covariates):
            delta = arm_covariates - query
            kernel = np.exp(
                -0.5 * np.sum((delta / bandwidth) ** 2, axis=1)
            )
            design = np.column_stack([np.ones(indices.sum()), delta])
            moment = design.T @ (kernel[:, None] * design)
            slope_scale = max(float(np.trace(moment[1:, 1:])), 1.0)
            moment[1:, 1:] += (
                local_ridge * slope_scale / dimension * np.eye(dimension)
            )
            raw_weights = np.linalg.pinv(moment)[0] @ (design.T * kernel)
            total = float(np.sum(raw_weights))
            if not np.isfinite(total) or abs(total) <= 1e-10:
                raise ValueError("Unstable local-linear Frechet weights.")
            arm_predictions[query_index] = (
                raw_weights @ arm_scales / total
            )
        predictions.append(arm_predictions)
    return predictions, (bandwidths[0], bandwidths[1])


def kurisu_radial_dr_scales(
    treatment: np.ndarray,
    covariates: np.ndarray,
    observed_scales: np.ndarray,
    *,
    nuisance_method: str,
    nuisance_covariates: np.ndarray | None = None,
    propensity_covariates: np.ndarray | None = None,
    propensity_bounds: tuple[float, float] = (0.05, 0.95),
    covariance_ridge: float = 1e-6,
    moment_scope: str = "arm",
    local_bandwidth_scale: float = 1.0,
    local_ridge: float = 1e-8,
) -> KurisuRadialDRScales:
    """Estimate DR-GATE in radial coordinates using global or local regression."""
    if nuisance_method not in {"global", "local"}:
        raise ValueError("nuisance_method must be 'global' or 'local'.")
    treatment = np.asarray(treatment, dtype=float).reshape(-1)
    covariates = _as_2d(covariates)
    observed_scales = np.asarray(observed_scales, dtype=float).reshape(-1)
    outcome_covariates = (
        covariates
        if nuisance_covariates is None
        else _as_2d(nuisance_covariates)
    )
    propensity_inputs = (
        covariates
        if propensity_covariates is None
        else _as_2d(propensity_covariates)
    )
    if observed_scales.size != treatment.size:
        raise ValueError("observed_scales and treatment have incompatible shapes.")
    if outcome_covariates.shape[0] != treatment.size:
        raise ValueError(
            "nuisance_covariates and treatment have incompatible shapes."
        )
    if propensity_inputs.shape[0] != treatment.size:
        raise ValueError(
            "propensity_covariates and treatment have incompatible shapes."
        )
    lower, upper = propensity_bounds
    if not 0.0 < lower < upper < 1.0:
        raise ValueError("propensity_bounds must satisfy 0 < lower < upper < 1.")

    propensity_model = LogisticRegression(penalty=None, max_iter=1000).fit(
        propensity_inputs, treatment
    )
    propensity = np.clip(
        propensity_model.predict_proba(propensity_inputs)[:, 1], lower, upper
    )
    if nuisance_method == "global":
        nuisance_predictions = _radial_global_frechet_predictions(
            treatment,
            outcome_covariates,
            observed_scales,
            covariance_ridge=covariance_ridge,
            moment_scope=moment_scope,
        )
        bandwidths: tuple[float, ...] = ()
    else:
        nuisance_predictions, bandwidths = _radial_local_frechet_predictions(
            treatment,
            outcome_covariates,
            observed_scales,
            bandwidth_scale=local_bandwidth_scale,
            local_ridge=local_ridge,
        )

    pseudo_scales = []
    maximum_inverse_propensity = 0.0
    for arm in (0, 1):
        arm_probability = propensity if arm == 1 else 1.0 - propensity
        rho = (treatment == float(arm)).astype(float) / arm_probability
        maximum_inverse_propensity = max(
            maximum_inverse_propensity, float(np.max(rho))
        )
        scales = nuisance_predictions[arm].copy()
        observed_indices = treatment == float(arm)
        scales[observed_indices] += rho[observed_indices] * (
            observed_scales[observed_indices]
            - nuisance_predictions[arm][observed_indices]
        )
        pseudo_scales.append(scales)

    all_scales = np.concatenate(pseudo_scales)
    return KurisuRadialDRScales(
        endpoint_scales=np.asarray(
            [np.mean(scales) for scales in pseudo_scales]
        ),
        nuisance_method=nuisance_method,
        local_bandwidths=bandwidths,
        geodesic_extrapolation_failures=int(np.sum(all_scales <= 0.0)),
        minimum_pseudo_scale=float(np.min(all_scales)),
        maximum_inverse_propensity=maximum_inverse_propensity,
        conditional_nuisance_argmins=2 * treatment.size,
        geodesic_pseudo_outcomes=2 * treatment.size,
        final_frechet_argmins=2,
    )


def kurisu_quotient_dr_gate(
    treatment: np.ndarray,
    covariates: np.ndarray,
    outcomes: np.ndarray,
    time: np.ndarray,
    *,
    nuisance_method: str,
    nuisance_covariates: np.ndarray | None = None,
    propensity_covariates: np.ndarray | None = None,
    gauge: RadialQuotientGauge | None = None,
    solver_options: dict | None = None,
    propensity_bounds: tuple[float, float] = (0.05, 0.95),
    covariance_ridge: float = 1e-6,
    moment_scope: str = "arm",
    local_bandwidth_scale: float = 1.0,
    local_ridge: float = 1e-8,
) -> KurisuQuotientDRResult:
    """Compute the two DR-GATE centers on the positive rays of the radial model."""
    treatment = np.asarray(treatment, dtype=float).reshape(-1)
    covariates = _as_2d(covariates)
    outcomes = _as_2d(outcomes)
    if gauge is None:
        gauge = prepare_radial_quotient_gauge(
            treatment, outcomes, time, solver_options=solver_options
        )
    radial = kurisu_radial_dr_scales(
        treatment,
        covariates,
        gauge.observed_scales,
        nuisance_method=nuisance_method,
        nuisance_covariates=nuisance_covariates,
        propensity_covariates=propensity_covariates,
        propensity_bounds=propensity_bounds,
        covariance_ridge=covariance_ridge,
        moment_scope=moment_scope,
        local_bandwidth_scale=local_bandwidth_scale,
        local_ridge=local_ridge,
    )
    endpoints = radial.endpoint_scales[:, None] * gauge.unit_directions
    return KurisuQuotientDRResult(
        endpoints=endpoints,
        endpoint_results=(),
        nuisance_method=radial.nuisance_method,
        local_bandwidths=radial.local_bandwidths,
        geodesic_extrapolation_failures=(
            radial.geodesic_extrapolation_failures
        ),
        minimum_pseudo_scale=radial.minimum_pseudo_scale,
        maximum_inverse_propensity=radial.maximum_inverse_propensity,
        conditional_nuisance_argmins=radial.conditional_nuisance_argmins,
        geodesic_pseudo_outcomes=radial.geodesic_pseudo_outcomes,
        final_frechet_argmins=radial.final_frechet_argmins,
    )


def intrinsic_quotient_mean_at_dose(
    weights_model: CausalKernelWeights,
    dose: float,
    srsfs: np.ndarray,
    time: np.ndarray,
    *,
    reference_covariates: np.ndarray | None = None,
    solver_options: dict | None = None,
) -> QuotientMeanResult:
    weights = weights_model.weights(
        dose, reference_covariates, normalize=True
    )
    return weighted_quotient_mean(
        srsfs,
        weights,
        time,
        **({} if solver_options is None else solver_options),
    )
