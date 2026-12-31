"""Cross-fitted Hilbert-valued continuous-dose DR comparisons.

Bhattacharjee et al. (2025), arXiv:2506.22754, Eq. (7), with the
observation-average normalization 1/n. Kennedy et al. (2017), JRSSB,
doi:10.1111/rssb.12212, pseudo-outcome followed by local-linear smoothing.
Each method selects its bandwidth against the same cross-fitted pseudo-outcomes.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.model_selection import KFold

from .estimators import CausalKRR, tune_causal_krr


DEFAULT_BANDWIDTHS = (.00625, .0125, .025, .04, .06, .09, .135,
                      .2, .3, .45, .675, 1., 1.5, 2.)
KENNEDY = 'DR-Kennedy-CF'
CTROCIN = 'DR-Bhattacharjee-CF'


def gaussian_kernel(delta, bandwidth):
    return np.exp(-0.5 * (np.asarray(delta) / bandwidth) ** 2) / (
        np.sqrt(2 * np.pi) * bandwidth
    )


class FunctionalScores:
    """Lossless rank-five coordinates for this DGP, fitted on training curves."""
    def fit(self, curves):
        curves = np.asarray(curves, dtype=float)
        self.mean_ = curves.mean(axis=0)
        _, singular, axes = np.linalg.svd(curves - self.mean_, full_matrices=False)
        rank = min(5, int(np.sum(singular > max(singular[0], 1.) * 1e-10)))
        if rank < 1:
            raise ValueError("The functional covariate has no varying component.")
        self.axes_ = axes[:rank]
        self.scale_ = np.maximum(
            ((curves - self.mean_) @ self.axes_.T).std(axis=0), 1e-10
        )
        return self

    def transform(self, curves):
        return (np.asarray(curves) - self.mean_) @ self.axes_.T / self.scale_


class DoseDensity:
    """Fitted uniform/logit-normal mixture; the design mixture mass is fixed.

    All location coefficients and residual scale are estimated, not supplied
    from the DGP. The marginal option deliberately omits covariate adjustment.
    """
    def __init__(self, mixture=0.2, model="conditional"):
        if not 0 <= mixture < 1 or model not in {"conditional", "marginal"}:
            raise ValueError("Invalid density specification.")
        self.mixture = float(mixture)
        self.model = model

    def _design(self, scores):
        scores = np.asarray(scores)
        return np.column_stack((np.ones(len(scores)), scores)) if (
            self.model == "conditional"
        ) else np.ones((len(scores), 1))

    def fit(self, treatment, scores):
        x = np.asarray(treatment, dtype=float)
        if np.any((x <= 0) | (x >= 1)):
            raise ValueError("Continuous DR requires doses strictly inside (0,1).")
        z = self._design(scores)
        u = logit(x)
        beta = np.linalg.lstsq(z, u, rcond=None)[0]
        sigma = np.clip(np.sqrt(np.mean((u - z @ beta) ** 2)), .05, 5.)
        log_jacobian = -np.log(x) - np.log1p(-x)

        def objective(par):
            residual = u - z @ par[:-1]
            variance = np.exp(2 * par[-1])
            log_normal = (-.5 * residual ** 2 / variance - par[-1]
                          - .5 * np.log(2 * np.pi) + log_jacobian)
            log_component = np.log1p(-self.mixture) + log_normal
            if self.mixture:
                log_density = np.logaddexp(np.log(self.mixture), log_component)
                responsibility = np.exp(log_component - log_density)
            else:
                log_density = log_component
                responsibility = np.ones_like(x)
            penalty = 1e-6 * np.sum(par[1:-1] ** 2)
            grad_beta = -z.T @ (responsibility * residual / variance) / len(x)
            grad_beta[1:] += 2e-6 * par[1:-1]
            grad_sigma = np.mean(responsibility * (1 - residual ** 2 / variance))
            return -np.mean(log_density) + penalty, np.r_[grad_beta, grad_sigma]

        fit = minimize(objective, np.r_[beta, np.log(sigma)], jac=True,
                       method="L-BFGS-B",
                       bounds=[(None, None)] * z.shape[1] + [(np.log(.05), np.log(5.))],
                       options={"maxiter": 500, "ftol": 1e-11})
        if not fit.success or not np.isfinite(fit.fun):
            raise RuntimeError(f"Treatment-density fit failed: {fit.message}")
        self.beta_, self.sigma_ = fit.x[:-1], float(np.exp(fit.x[-1]))
        self.iterations_ = int(fit.nit)
        return self

    def paired(self, treatment, scores):
        x = np.asarray(treatment, dtype=float)
        location = self._design(scores) @ self.beta_
        return self.mixture + (1 - self.mixture) * gaussian_kernel(
            logit(x) - location, self.sigma_
        ) / (x * (1 - x))

    def matrix(self, doses, scores):
        x = np.asarray(doses, dtype=float)[:, None]
        location = (self._design(scores) @ self.beta_)[None, :]
        return self.mixture + (1 - self.mixture) * gaussian_kernel(
            logit(x) - location, self.sigma_
        ) / (x * (1 - x))


def local_linear_weights(treatment, queries, bandwidth, *, leave_one_out=False):
    """Intercept weights; no outcome data enter the smoothing matrix."""
    x, q = np.asarray(treatment), np.asarray(queries)
    delta = x[None, :] - q[:, None]
    # Rowwise rescaling avoids underflow and does not change local-linear fits.
    log_weights = -.5 * (delta / bandwidth) ** 2
    if leave_one_out:
        if len(x) != len(q) or not np.array_equal(x, q):
            raise ValueError("LOO queries must be the training doses in order.")
        np.fill_diagonal(log_weights, -np.inf)
    weights = np.exp(log_weights - np.max(log_weights, axis=1)[:, None])
    s0 = weights.sum(axis=1)
    s1 = (weights * delta).sum(axis=1)
    s2 = (weights * delta ** 2).sum(axis=1)
    determinant = s0 * s2 - s1 ** 2
    if np.any(determinant <= 1e-12 * np.maximum(s0 * s2, 1e-30)):
        raise ValueError("Insufficient local dose variation for this bandwidth.")
    return weights * (s2[:, None] - s1[:, None] * delta) / determinant[:, None]


@dataclass
class FoldNuisance:
    training: np.ndarray
    held_out: np.ndarray
    scores: FunctionalScores
    density: DoseDensity
    outcome: object
    regularization: float


class LinearDoseOutcome:
    """Calibration model: linear dose plus functional scores, omitting curvature."""
    def fit(self, x, v, y):
        self.scores_ = FunctionalScores().fit(v)
        self.reference_ = v
        z = np.column_stack((np.ones(len(x)), x, self.scores_.transform(v)))
        self.coef_ = np.linalg.lstsq(z, y, rcond=None)[0]
        return self

    def conditional(self, x, v):
        z = np.column_stack((np.ones(len(x)), x, self.scores_.transform(v)))
        return z @ self.coef_

    def partial_mean(self, doses):
        # Training score means vanish by construction.
        return self.coef_[0][None, :] + np.asarray(doses)[:, None] * self.coef_[1]


def fit_cross_fitted_nuisances(x, v, y, time, *, seed, folds=5,
                             mixture=.2, density_model="conditional",
                             outcome_model="krr", regularization_grid=(1e-4, 1e-3, 1e-2),
                             validation_repeats=5):
    if not 2 <= folds <= len(x) // 4:
        raise ValueError("Use at least two folds and four held-out observations per fold.")
    if outcome_model not in {"krr", "linear_dose"}:
        raise ValueError("Unknown outcome nuisance model.")
    fitted = []
    for k, (train, held) in enumerate(KFold(folds, shuffle=True, random_state=seed).split(x)):
        score_map = FunctionalScores().fit(v[train])
        density = DoseDensity(mixture, density_model).fit(x[train], score_map.transform(v[train]))
        if outcome_model == "krr":
            tune = tune_causal_krr(
                x[train], v[train], y[train], treatment_type="continuous",
                output_grid=time, regularization_grid=regularization_grid,
                output_operator_grid=("identity",), validation_repeats=validation_repeats,
                seed=(seed + k + 1) % (2 ** 32 - 1),
            )
            ridge = float(tune["regularization"])
            outcome = CausalKRR(
                ridge, treatment_type="continuous", output_operator="identity",
                treatment_bandwidth=tune["treatment_bandwidth"],
                covariate_bandwidth=tune["covariate_bandwidth"],
            ).fit(x[train], v[train], y[train], output_grid=time)
        else:
            ridge = 0.
            outcome = LinearDoseOutcome().fit(x[train], v[train], y[train])
        fitted.append(FoldNuisance(train, held, score_map, density, outcome, ridge))
    return fitted


def kennedy_pseudo_outcomes(x, v, y, fitted, *, density_floor=.01):
    pseudo = np.empty_like(y)
    observed_density = np.empty(len(x))
    for fold in fitted:
        train, held = fold.training, fold.held_out
        score_held = fold.scores.transform(v[held])
        density = fold.density.paired(x[held], score_held)
        observed_density[held] = density
        # Both marginalizations use training-fold covariates only.
        marginal_density = fold.density.matrix(x[held], fold.scores.transform(v[train])).mean(axis=1)
        mean_response = fold.outcome.partial_mean(x[held])
        residual = y[held] - fold.outcome.conditional(x[held], v[held])
        pseudo[held] = mean_response + residual * (
            marginal_density / np.maximum(density, density_floor)
        )[:, None]
    return pseudo, observed_density


def localized_dr(x, v, y, doses, fitted, bandwidth, *, density_floor=.01):
    estimate = np.zeros((len(doses), y.shape[1]))
    densities, effective_sizes = [], []
    for j, dose in enumerate(doses):
        row_weights = np.empty(len(x))
        for fold in fitted:
            held = fold.held_out
            query = np.full(len(held), dose)
            mean = fold.outcome.conditional(query, v[held])
            density = fold.density.paired(query, fold.scores.transform(v[held]))
            weight = gaussian_kernel(x[held] - dose, bandwidth) / np.maximum(density, density_floor)
            estimate[j] += (mean + weight[:, None] * (y[held] - mean)).sum(axis=0) / len(x)
            row_weights[held] = weight
            densities.extend(density)
        effective_sizes.append(row_weights.sum() ** 2 / np.sum(row_weights ** 2))
    densities = np.asarray(densities)
    return estimate, {
        "query_density_min": float(densities.min()),
        "query_density_floor_fraction": float(np.mean(densities < density_floor)),
        "local_weight_ess_min": float(np.min(effective_sizes)),
        "local_weight_ess_mean": float(np.mean(effective_sizes)),
    }


def query_nuisances(x, v, y, queries, fitted, *, density_floor=.01,
                    query_chunk=8):
    """Cache m_{-k(j)}(q,V_j) and p_{-k(j)}(q|V_j) for each subject j."""
    queries = np.asarray(queries)
    means = np.empty((len(queries), len(x), y.shape[1]))
    densities = np.empty((len(queries), len(x)))
    for fold in fitted:
        held = fold.held_out
        densities[:, held] = fold.density.matrix(
            queries, fold.scores.transform(v[held]))
        for start in range(0, len(queries), query_chunk):
            q = queries[start:start + query_chunk]
            mean = fold.outcome.conditional(
                np.repeat(q, len(held)), np.tile(v[held], (len(q), 1)))
            means[start:start + len(q), held, :] = mean.reshape(
                len(q), len(held), y.shape[1])
    if not np.isfinite(means).all() or not np.isfinite(densities).all():
        raise FloatingPointError('Nonfinite cached nuisance predictions.')
    return means, np.maximum(densities, density_floor)


def localized_from_cache(x, y, queries, means, densities, bandwidth,
                         *, leave_one_out=False):
    """For leave-one-out tuning, omit the entire ith summand."""
    weights = gaussian_kernel(x[None, :] - queries[:, None], bandwidth) / densities
    count = len(x)
    mean_sum = means.sum(axis=1)
    if leave_one_out:
        if not np.array_equal(queries, x) or count < 2:
            raise ValueError('LOO requires observed queries in observation order.')
        np.fill_diagonal(weights, 0.)
        mean_sum = mean_sum - means[np.arange(count), np.arange(count)]
        count -= 1
    return (mean_sum + np.einsum('ij,ijt->it', weights,
                                y[None, :, :] - means)) / count


def choose_bandwidths(x, y, doses, time, pseudo, observed_cache, query_cache,
                     candidates=DEFAULT_BANDWIDTHS):
    """Return separately selected surfaces, full score curves and surface banks."""
    candidates = np.asarray(sorted(set(candidates)), dtype=float)
    if (not len(candidates) or not np.isfinite(candidates).all()
            or (candidates <= 0).any()):
        raise ValueError('Bandwidths must be finite and positive.')
    scores = {m: np.full(len(candidates), np.inf) for m in (KENNEDY, CTROCIN)}
    banks = {m: np.full((len(candidates), len(doses), y.shape[1]), np.nan)
             for m in scores}
    for j, h in enumerate(candidates):
        for method in scores:
            try:
                if method == KENNEDY:
                    prediction = local_linear_weights(x, x, h, leave_one_out=True) @ pseudo
                    surface = local_linear_weights(x, doses, h) @ pseudo
                else:
                    prediction = localized_from_cache(
                        x, y, x, *observed_cache, h, leave_one_out=True)
                    surface = localized_from_cache(x, y, doses, *query_cache, h)
                loss = np.mean(np.trapezoid((prediction - pseudo) ** 2, time, axis=1))
                if not np.isfinite(surface).all() or not np.isfinite(loss):
                    raise FloatingPointError('Nonfinite bandwidth candidate.')
                scores[method][j] = loss
                banks[method][j] = surface
            except (ValueError, FloatingPointError):
                # Invalid candidates remain explicit; no replication is dropped.
                continue
    indices = {}
    for method, values in scores.items():
        if not np.isfinite(values).any():
            raise ValueError(f'No numerically valid bandwidth for {method}.')
        indices[method] = int(np.argmin(values))
    selected = {m: banks[m][j] for m, j in indices.items()}
    diagnostics = {m: {'selected_dose_bandwidth': float(candidates[j]),
        'bandwidth_at_grid_boundary': float(j in (0, len(candidates) - 1)),
        'bandwidth_cv_score': float(scores[m][j]),
        'bandwidth_valid_candidates': float(np.isfinite(scores[m]).sum())}
        for m, j in indices.items()}
    return selected, diagnostics, candidates, scores, banks


def estimate_continuous_dr(x, v, y, doses, time, *, seed, mixture=.2, folds=5,
                       density_floor=.01, density_model='conditional',
                       outcome_model='krr', regularization_grid=(1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1),
                       validation_repeats=5, candidates=DEFAULT_BANDWIDTHS):
    """Cross-fit the nuisances once and tune the two DR estimators separately."""
    if not np.isfinite(density_floor) or density_floor <= 0:
        raise ValueError("Use a positive density floor.")
    x, v, y, doses, time = map(np.asarray, (x, v, y, doses, time))
    fitted = fit_cross_fitted_nuisances(
        x, v, y, time, seed=seed, folds=folds, mixture=mixture,
        density_model=density_model, outcome_model=outcome_model,
        regularization_grid=regularization_grid,
        validation_repeats=validation_repeats)
    pseudo, _ = kennedy_pseudo_outcomes(x, v, y, fitted, density_floor=density_floor)
    observed = query_nuisances(x, v, y, x, fitted, density_floor=density_floor)
    queries = query_nuisances(x, v, y, doses, fitted, density_floor=density_floor)
    result = choose_bandwidths(x, y, doses, time, pseudo, observed, queries, candidates)
    for diag in result[1].values():
        diag['cross_fitting_folds'] = float(folds)
    return result[0], result[1]
