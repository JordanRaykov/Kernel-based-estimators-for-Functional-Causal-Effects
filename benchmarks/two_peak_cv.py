"""Select the KRR ridge by cross-validation of squared quotient losses."""
import numpy as np
from scipy.linalg import cho_solve
from sklearn.model_selection import StratifiedKFold
from .estimators import CausalKernelWeights, rbf_kernel
from .two_peak import candidate_grid, four_run_distances_squared

RIDGES = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
FOLD_SEED = 1701  # Identical to the existing spline-propensity CV splits.


def loss_landmarks(bound=24.0):
    # Deterministic 3-level grid of the candidate class; no outcome or reference
    # is used to choose centers. Keep boundary centers, including zero.
    return candidate_grid(levels=3, bound=bound)


def select_ridge(treatment, covariates, amplitudes, *, bound=24.0, ridges=RIDGES):
    x = np.asarray(treatment, int)
    v = np.asarray(covariates, float)
    landmarks = loss_landmarks(bound)
    losses = four_run_distances_squared(amplitudes, landmarks)
    folds = min(5, int(np.bincount(x, minlength=2).min()))
    if folds < 2:
        raise ValueError("At least two observations per arm are needed for CV.")
    splitter = StratifiedKFold(folds, shuffle=True, random_state=FOLD_SEED)
    totals = np.zeros(len(ridges))
    details = []
    fold_ids = np.full(len(x), -1, int)
    for k, (train, valid) in enumerate(splitter.split(v, x)):
        fold_ids[valid] = k
        scores = []
        for j, ridge in enumerate(ridges):
            # Bandwidth is recomputed from this training fold only.
            fitted = CausalKernelWeights(float(ridge), "binary").fit(x[train], v[train])
            query = (x[valid, None] == x[None, train]) * rbf_kernel(
                v[valid], v[train], fitted.covariate_bandwidth_
            )
            coef = cho_solve(fitted.cholesky_, losses[train], check_finite=False)
            residual = query @ coef - losses[valid]
            sse = float(np.sum(residual**2))
            totals[j] += sse
            scores.append(sse / residual.size)
        details.append(
            dict(
                fold=k,
                train_size=len(train),
                validation_size=len(valid),
                bandwidth=float(fitted.covariate_bandwidth_),
                scores=scores,
            )
        )
    scores = totals / losses.size
    # Deterministic rule: largest ridge only in an exact numerical tie.
    best = np.flatnonzero(scores == scores.min())[-1]
    return float(ridges[best]), dict(
        selected_ridge=float(ridges[best]),
        ridge_grid=list(ridges),
        cv_mse=scores.tolist(),
        fold_scores=details,
        fold_ids=fold_ids.tolist(),
        folds=folds,
        fold_seed=FOLD_SEED,
        landmark_count=len(landmarks),
        landmarks=landmarks.tolist(),
        criterion="mean held-out squared error of raw scalar KRR loss predictions",
        refit="full-sample kernel weights, normalized separately within treatment query",
        targets_used_for_tuning=False,
    )
