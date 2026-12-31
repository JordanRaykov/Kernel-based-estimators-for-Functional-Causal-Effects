"""Fisher–Rao registration using a finite basis for the log derivative of the warp."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize


def l2_inner(x: np.ndarray, y: np.ndarray, time: np.ndarray) -> float:
    return float(np.trapezoid(np.asarray(x) * np.asarray(y), time))


def l2_norm(x: np.ndarray, time: np.ndarray) -> float:
    return float(np.sqrt(max(l2_inner(x, x, time), 0.0)))


def l2_distance(x: np.ndarray, y: np.ndarray, time: np.ndarray) -> float:
    return l2_norm(np.asarray(x) - np.asarray(y), time)


def srsf_from_curve(curve: np.ndarray, time: np.ndarray) -> np.ndarray:
    derivative = np.gradient(np.asarray(curve, dtype=float), time)
    return np.sign(derivative) * np.sqrt(np.abs(derivative))


def curve_from_srsf(
    q: np.ndarray, time: np.ndarray, initial_value: float = 0.0
) -> np.ndarray:
    derivative = np.asarray(q, dtype=float) * np.abs(q)
    return initial_value + cumulative_trapezoid(
        derivative, time, initial=0.0
    )


def _log_derivative_basis(time: np.ndarray, n_basis: int) -> np.ndarray:
    columns = [
        np.sqrt(2.0) * np.cos(np.pi * (j + 1) * time)
        for j in range(n_basis)
    ]
    return np.column_stack(columns)


def log_derivative_warp(time: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """Construct a smooth endpoint-preserving monotone warping."""
    time = np.asarray(time, dtype=float)
    coefficients = np.asarray(coefficients, dtype=float)
    if coefficients.size == 0:
        return time.copy()
    log_velocity = _log_derivative_basis(time, coefficients.size) @ coefficients
    log_velocity -= np.max(log_velocity)
    velocity = np.exp(log_velocity)
    gamma = cumulative_trapezoid(velocity, time, initial=0.0)
    if gamma[-1] <= 0:
        raise FloatingPointError("Warping normalization is non-positive.")
    gamma /= gamma[-1]
    gamma[0], gamma[-1] = 0.0, 1.0
    return gamma


def warp_srsf(q: np.ndarray, time: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """Apply the unitary SRSF action ``(q o gamma) sqrt(gamma')``."""
    gamma = np.asarray(gamma, dtype=float)
    velocity = np.clip(np.gradient(gamma, time), 1e-8, None)
    composed = np.interp(gamma, time, np.asarray(q, dtype=float))
    return composed * np.sqrt(velocity)


@dataclass(frozen=True)
class AlignmentResult:
    aligned: np.ndarray
    gamma: np.ndarray
    distance: float
    coefficients: np.ndarray
    success: bool
    iterations: int


def align_srsf(
    reference: np.ndarray,
    moving: np.ndarray,
    time: np.ndarray,
    *,
    n_basis: int = 4,
    n_starts: int = 1,
    maxiter: int = 60,
    coefficient_bound: float = 2.5,
    random_state: int | np.random.Generator | None = None,
    initial_coefficients: np.ndarray | None = None,
    retry_failed: bool = False,
) -> AlignmentResult:
    """Approximately align ``moving`` to ``reference`` in SRSF geometry."""
    rng = (
        random_state
        if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )
    reference = np.asarray(reference, dtype=float)
    moving = np.asarray(moving, dtype=float)

    def objective(coefficients: np.ndarray) -> float:
        gamma = log_derivative_warp(time, coefficients)
        residual = reference - warp_srsf(moving, time, gamma)
        return l2_inner(residual, residual, time)

    if n_basis < 0 or n_starts < 1 or maxiter < 1 or coefficient_bound <= 0:
        raise ValueError("Invalid alignment basis, starts, iterations or bound.")
    if n_basis == 0:
        return AlignmentResult(
            moving.copy(), np.asarray(time).copy(),
            l2_distance(reference, moving, time), np.zeros(0), True, 0,
        )
    starts = [np.zeros(n_basis)]
    if initial_coefficients is not None:
        initial = np.asarray(initial_coefficients, dtype=float)
        if initial.shape != (n_basis,) or not np.all(np.isfinite(initial)):
            raise ValueError("initial_coefficients must match the warping basis.")
        starts.insert(0, np.clip(initial, -coefficient_bound, coefficient_bound))
    starts.extend(np.clip(rng.normal(scale=0.25, size=n_basis),
                          -coefficient_bound, coefficient_bound)
                  for _ in range(n_starts - 1))
    bounds = [(-coefficient_bound, coefficient_bound)] * n_basis
    best_value = np.inf
    best_x = None
    best_success = False
    best_iterations = 0
    for start in starts:
        # Retaining the starting warp is essential for monotone warm starts:
        # a failed or worse numerical optimization cannot replace it.
        value = objective(start)
        if value < best_value:
            best_value, best_x = value, start.copy()
            best_success, best_iterations = False, 0
        result = minimize(
            objective, start, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": maxiter, "ftol": 1e-10, "maxls": 50},
        )
        if retry_failed and not result.success:
            retry = minimize(
                objective, result.x if np.isfinite(result.fun) else start,
                method="Powell", bounds=bounds,
                options={"maxiter": maxiter, "ftol": 1e-10, "xtol": 1e-7},
            )
            if np.isfinite(retry.fun) and (
                not np.isfinite(result.fun) or retry.fun <= result.fun
            ):
                result = retry
        if np.isfinite(result.fun) and result.fun <= best_value:
            best_value, best_x = float(result.fun), np.asarray(result.x).copy()
            best_success, best_iterations = bool(result.success), int(result.nit)
    assert best_x is not None
    # A zero squared distance already attains the nonnegative lower bound.
    if best_value <= 1e-14 * max(1.0, l2_inner(reference, reference, time)):
        best_success = True
    gamma = log_derivative_warp(time, best_x)
    aligned = warp_srsf(moving, time, gamma)
    return AlignmentResult(
        aligned=aligned, gamma=gamma,
        distance=float(np.sqrt(max(best_value, 0.0))),
        coefficients=best_x, success=best_success, iterations=best_iterations,
    )


def quotient_distance(
    q1: np.ndarray,
    q2: np.ndarray,
    time: np.ndarray,
    **alignment_kwargs,
) -> float:
    return align_srsf(q1, q2, time, **alignment_kwargs).distance


@dataclass(frozen=True)
class QuotientMeanResult:
    mean: np.ndarray
    objective: float
    converged: bool
    iterations: int
    failed_alignments: int
    alignment_attempts: int
    weight_sum: float
    quotient_step: float
    relative_objective_change: float
    start_objective_spread: float
    objective_history: tuple[float, ...]
    solver: str = "legacy"
    stop_reason: str = "legacy"
    mean_residual: float = float("nan")
    final_failed_alignments: int = 0
    start_objectives: tuple[float, ...] = ()
    start_converged: tuple[bool, ...] = ()
    alignment_coefficients: np.ndarray | None = None
    active_indices: np.ndarray | None = None


def weighted_quotient_mean(
    srsfs: np.ndarray,
    weights: np.ndarray,
    time: np.ndarray,
    *,
    n_basis: int = 4,
    alignment_starts: int = 1,
    mean_starts: int = 1,
    maxiter: int = 12,
    alignment_maxiter: int = 60,
    coefficient_bound: float = 2.5,
    update_relaxation: float = 1.0,
    tolerance: float = 1e-4,
    objective_tolerance: float | None = None,
    norm_bound: float | None = None,
    solver: str = "legacy",
    random_state: int | np.random.Generator | None = None,
) -> QuotientMeanResult:
    """Approximate a weighted center with finite-dimensional registration.

    The default accepts signed weights. The monotone solver requires nonnegative
    weights. Neither solver certifies global optimality or Sobolev feasibility."""
    if solver == "monotone":
        return _weighted_quotient_mean_monotone(
            srsfs, weights, time, n_basis=n_basis,
            alignment_starts=alignment_starts, mean_starts=mean_starts,
            maxiter=maxiter, alignment_maxiter=alignment_maxiter,
            coefficient_bound=coefficient_bound,
            update_relaxation=update_relaxation, tolerance=tolerance,
            objective_tolerance=objective_tolerance, norm_bound=norm_bound,
            random_state=random_state,
        )
    if solver != "legacy":
        raise ValueError("solver must be 'legacy' or 'monotone'.")
    srsfs = np.asarray(srsfs, dtype=float)
    weights = np.asarray(weights, dtype=float).reshape(-1)
    if srsfs.ndim != 2 or srsfs.shape[0] != weights.size:
        raise ValueError("srsfs and weights have incompatible shapes.")
    weight_sum = float(np.sum(weights))
    if not np.isfinite(weight_sum) or abs(weight_sum) < 1e-10:
        raise ValueError("Weights do not reproduce constants stably.")
    normalized = weights / weight_sum
    objective_tolerance = (
        tolerance if objective_tolerance is None else objective_tolerance
    )
    if tolerance <= 0.0 or objective_tolerance <= 0.0:
        raise ValueError("Convergence tolerances must be positive.")
    if not 0.0 < update_relaxation <= 1.0:
        raise ValueError("update_relaxation must lie in (0, 1].")
    rng = (
        random_state
        if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )

    candidate_indices = [int(np.argmax(np.abs(normalized)))]
    if mean_starts > 1:
        remaining = np.setdiff1d(np.arange(srsfs.shape[0]), candidate_indices)
        extra = rng.choice(
            remaining,
            size=min(mean_starts - 1, remaining.size),
            replace=False,
        )
        candidate_indices.extend(int(index) for index in np.atleast_1d(extra))

    candidate_results = []
    for start_index in candidate_indices:
        template = srsfs[start_index].copy()
        failed = 0
        alignment_attempts = 0
        converged = False
        iterations = 0
        quotient_step = np.inf
        relative_objective_change = np.inf
        objective_history: list[float] = []
        previous_objective = None
        for iteration in range(1, maxiter + 1):
            aligned = np.empty_like(srsfs)
            squared_distances = np.empty(srsfs.shape[0])
            for i, moving in enumerate(srsfs):
                result = align_srsf(
                    template,
                    moving,
                    time,
                    n_basis=n_basis,
                    n_starts=alignment_starts,
                    maxiter=alignment_maxiter,
                    coefficient_bound=coefficient_bound,
                    random_state=rng,
                )
                aligned[i] = result.aligned
                squared_distances[i] = result.distance**2
                failed += int(not result.success)
                alignment_attempts += 1
            objective = float(normalized @ squared_distances)
            objective_history.append(objective)
            if previous_objective is not None:
                relative_objective_change = abs(
                    objective - previous_objective
                ) / max(1.0, abs(objective), abs(previous_objective))
                quotient_threshold = tolerance * max(
                    1.0, l2_norm(template, time)
                )
                if (
                    quotient_step <= quotient_threshold
                    and relative_objective_change <= objective_tolerance
                ):
                    converged = True
                    iterations = iteration
                    break

            aligned_average = normalized @ aligned
            update = (
                (1.0 - update_relaxation) * template
                + update_relaxation * aligned_average
            )
            if norm_bound is not None:
                update_norm = l2_norm(update, time)
                if update_norm > norm_bound:
                    update *= norm_bound / update_norm
            step_alignment = align_srsf(
                template,
                update,
                time,
                n_basis=n_basis,
                n_starts=alignment_starts,
                maxiter=alignment_maxiter,
                coefficient_bound=coefficient_bound,
                random_state=rng,
            )
            quotient_step = step_alignment.distance
            failed += int(not step_alignment.success)
            alignment_attempts += 1
            previous_objective = objective
            template = update
            iterations = iteration

        squared_distances = np.empty(srsfs.shape[0])
        for i, moving in enumerate(srsfs):
            result = align_srsf(
                template,
                moving,
                time,
                n_basis=n_basis,
                n_starts=alignment_starts,
                maxiter=alignment_maxiter,
                coefficient_bound=coefficient_bound,
                random_state=rng,
            )
            squared_distances[i] = result.distance**2
            failed += int(not result.success)
            alignment_attempts += 1
        objective = float(normalized @ squared_distances)
        if not objective_history or objective != objective_history[-1]:
            if objective_history:
                relative_objective_change = abs(
                    objective - objective_history[-1]
                ) / max(1.0, abs(objective), abs(objective_history[-1]))
            objective_history.append(objective)
        candidate_results.append(
            {
                "mean": template,
                "objective": objective,
                "converged": converged,
                "iterations": iterations,
                "failed_alignments": failed,
                "alignment_attempts": alignment_attempts,
                "weight_sum": weight_sum,
                "quotient_step": float(quotient_step),
                "relative_objective_change": float(relative_objective_change),
                "objective_history": tuple(objective_history),
            }
        )

    objectives = np.asarray(
        [candidate["objective"] for candidate in candidate_results], dtype=float
    )
    best = candidate_results[int(np.argmin(objectives))]
    return QuotientMeanResult(
        **best,
        start_objective_spread=float(np.max(objectives) - np.min(objectives)),
    )


def _weighted_quotient_mean_monotone(
    srsfs, weights, time, *, n_basis, alignment_starts, mean_starts, maxiter,
    alignment_maxiter, coefficient_bound, update_relaxation, tolerance,
    objective_tolerance, norm_bound, random_state,
) -> QuotientMeanResult:
    """Alternate loss-decreasing registration and weighted mean updates for nonnegative weights."""
    q = np.asarray(srsfs, dtype=float)
    weights = np.asarray(weights, dtype=float).reshape(-1)
    time = np.asarray(time, dtype=float)
    if q.ndim != 2 or q.shape != (weights.size, time.size):
        raise ValueError("srsfs, weights and time have incompatible shapes.")
    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(weights)):
        raise ValueError("SRSFs and weights must be finite.")
    if time.size < 2 or not np.all(np.diff(time) > 0):
        raise ValueError("time must be a strictly increasing grid.")
    if not np.isclose(time[0], 0.0) or not np.isclose(time[-1], 1.0):
        raise ValueError("The warping grid must run from 0 to 1.")
    if np.any(weights < 0):
        raise ValueError("The monotone solver requires nonnegative weights; "
                         "signed weights need a different optimization method.")
    total = float(weights.sum())
    if total <= 1e-10 or not np.isfinite(total):
        raise ValueError("Weights do not reproduce constants stably.")
    if min(maxiter, alignment_maxiter, alignment_starts, mean_starts) < 1:
        raise ValueError("Iteration and start counts must be positive.")
    objective_tolerance = tolerance if objective_tolerance is None else objective_tolerance
    if tolerance <= 0 or objective_tolerance <= 0 or not 0 < update_relaxation <= 1:
        raise ValueError("Invalid convergence tolerance or relaxation.")
    if norm_bound is not None and (not np.isfinite(norm_bound) or norm_bound <= 0):
        raise ValueError("norm_bound must be finite and positive.")
    active = weights > 0
    q, w = q[active], weights[active] / total
    rng = random_state if isinstance(random_state, np.random.Generator) else np.random.default_rng(random_state)
    indices = [int(np.argmax(w))]
    remaining = np.setdiff1d(np.arange(len(w)), indices)
    if mean_starts > 1:
        indices.extend(rng.choice(remaining, size=min(mean_starts - 1, len(remaining)), replace=False).tolist())

    def project(value):
        value = np.asarray(value).copy()
        norm = l2_norm(value, time)
        if norm_bound is not None and norm > norm_bound:
            value *= norm_bound / norm
        return value

    candidates = []
    for start_index in indices:
        template = project(q[start_index])
        coefficients = np.zeros((len(w), n_basis))
        failed, attempts = 0, 0

        def registrations(center, previous):
            nonlocal failed, attempts
            aligned, coeffs, losses, successes = [], [], [], []
            for moving, initial in zip(q, previous):
                result = align_srsf(
                    center, moving, time, n_basis=n_basis,
                    n_starts=alignment_starts, maxiter=alignment_maxiter,
                    coefficient_bound=coefficient_bound, random_state=rng,
                    initial_coefficients=initial, retry_failed=True,
                )
                aligned.append(result.aligned)
                coeffs.append(result.coefficients)
                losses.append(result.distance ** 2)
                successes.append(result.success)
            failed += sum(not flag for flag in successes)
            attempts += len(w)
            return np.asarray(aligned), np.asarray(coeffs), float(w @ losses), sum(not flag for flag in successes)

        aligned, coefficients, objective, final_failed = registrations(template, coefficients)
        history = [objective]
        converged, reason = False, "maximum_iterations"
        step, relative_change = np.inf, np.inf
        residual = l2_distance(project(w @ aligned), template, time)
        for iteration in range(1, maxiter + 1):
            target = project(w @ aligned)
            update = (1.0 - update_relaxation) * template + update_relaxation * target
            next_aligned, next_coefficients, next_objective, next_failed = registrations(update, coefficients)
            slack = 1e-12 * max(1.0, abs(objective))
            if next_objective > objective + slack:
                reason = "descent_check_failed"
                break
            step = l2_distance(template, update, time)
            relative_change = abs(next_objective - objective) / max(1.0, abs(objective), abs(next_objective))
            template, aligned, coefficients = update, next_aligned, next_coefficients
            objective, final_failed = next_objective, next_failed
            history.append(objective)
            # This unrelaxed fixed-registration residual cannot be made small
            # merely by selecting a tiny update relaxation.
            residual = l2_distance(project(w @ aligned), template, time)
            threshold = tolerance * max(1.0, l2_norm(template, time))
            if residual <= threshold and relative_change <= objective_tolerance and final_failed == 0:
                converged, reason = True, "mean_and_risk_tolerances"
                break
        if not converged and reason == "maximum_iterations" and residual <= tolerance * max(1.0, l2_norm(template, time)) and final_failed:
            reason = "registration_not_converged"
        candidates.append(dict(
            mean=template, objective=objective, converged=converged,
            iterations=iteration, failed_alignments=failed, alignment_attempts=attempts,
            weight_sum=total, quotient_step=step,
            relative_objective_change=relative_change, objective_history=tuple(history),
            solver="monotone", stop_reason=reason, mean_residual=residual,
            final_failed_alignments=final_failed,
            alignment_coefficients=coefficients.copy(),
            active_indices=np.flatnonzero(active),
        ))
    objectives = [item["objective"] for item in candidates]
    best = candidates[int(np.argmin(objectives))]
    return QuotientMeanResult(
        **best, start_objective_spread=float(max(objectives) - min(objectives)),
        start_objectives=tuple(objectives),
        start_converged=tuple(item["converged"] for item in candidates),
    )
