"""Two-peak geometry and simulation design adapted from Matuk et al. (2022)."""
from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq, minimize
from scipy.special import erf, expit
from scipy.stats import qmc
from .nonmonotone import (signature, clean_signature, intrinsic_h1,
                         signature_distance_squared)
from .phase_centered import curves_from_srsf

SIGNS = np.array([1, -1, 1, -1])
WIDTH = .07
CENTERS = np.array([.25, .75])
UPPER = 1.6
SCENARIOS = ('amplitude_timing', 'timing_only')


def peak_heights(v, noise, arm, *, scenario='amplitude_timing'):
    if scenario not in SCENARIOS:
        raise ValueError(f'Unknown two-peak scenario: {scenario}')
    c = np.sqrt(np.pi)/(4*np.sqrt(12))*(erf(np.sqrt(12)*.65)+erf(np.sqrt(12)*1.35))
    h = np.exp(-12*(v[:, 1]-.35)**2)-c
    base = np.array([[1., 1.], [1.15, .80]])[0 if scenario == 'timing_only' else arm]
    return base+.18*np.column_stack([h, .7*v[:, 0]])+.06*noise[:, :2]


def bump_curve(t, heights, width=WIDTH):
    t = np.asarray(t)
    values = np.exp(-.5*((t[..., None]-CENTERS)/width)**2)
    start = np.exp(-.5*(CENTERS/width)**2)
    return (values-start) @ np.asarray(heights)


def bump_derivative(t, heights, width=WIDTH):
    t = np.asarray(t)
    displacement = t[..., None]-CENTERS
    return (-displacement/width**2*np.exp(-.5*(displacement/width)**2)) @ np.asarray(heights)


def bump_signature(heights):
    """Exact run energies via the three extrema, independent of sample grids."""
    roots = [brentq(lambda t: float(bump_derivative(t, heights)), lo, hi, xtol=1e-14)
             for lo, hi in [(0., .35), (.35, .65), (.65, 1.)]]
    values = bump_curve(np.r_[0., roots, 1.], heights)
    changes = np.diff(values)
    if not np.array_equal(np.sign(changes), SIGNS):
        raise ValueError('Two-peak construction lost an extremum.')
    return np.sqrt(np.abs(changes))


def four_run_distances_squared(a, b):
    """Exact quotient distances on the closure of the +,-,+,- run family.

    A monotone sign-preserving matching either uses the four diagonal pairs,
    pools the positive runs, pools the negative runs, or takes one of two
    cross-pooling patterns. Cauchy--Schwarz bounds each pattern's correlation;
    proportional energy allocation attains the bound in the orbit closure.
    """
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    if a.shape[1] != 4 or b.shape[1] != 4 or np.any(a < 0) or np.any(b < 0):
        raise ValueError('Use nonnegative four-run amplitude vectors.')
    ap, an = np.linalg.norm(a[:, [0, 2]], axis=1), np.linalg.norm(a[:, [1, 3]], axis=1)
    bp, bn = np.linalg.norm(b[:, [0, 2]], axis=1), np.linalg.norm(b[:, [1, 3]], axis=1)
    corr = a @ b.T
    corr = np.maximum(corr, ap[:, None]*bp[None, :]+a[:, 3, None]*b[None, :, 3])
    corr = np.maximum(corr, a[:, 0, None]*b[None, :, 0]+an[:, None]*bn[None, :])
    corr = np.maximum(corr, a[:, 0, None]*bp[None, :]+an[:, None]*b[None, :, 3])
    corr = np.maximum(corr, ap[:, None]*b[None, :, 0]+a[:, 3, None]*bn[None, :])
    return np.maximum(0., np.sum(a*a, axis=1)[:, None]+np.sum(b*b, axis=1)[None, :]-2*corr)


def embed_signature(sig):
    """Represent a shorter alternating sign sequence by zeroing four slots."""
    signs, amps = clean_signature(*sig)
    if not len(signs):
        return np.zeros(4)
    offset = 0 if signs[0] == 1 else 1
    if len(signs)+offset > 4 or not np.array_equal(signs, SIGNS[offset:offset+len(signs)]):
        return None
    result = np.zeros(4)
    result[offset:offset+len(signs)] = amps
    return result


def distance_to_reference(sig, reference, resolution=81):
    embedded = embed_signature(sig)
    if embedded is not None:
        value = float(four_run_distances_squared(embedded, reference)[0, 0])
        return value, 'exact_four_run', 0.
    target = clean_signature(SIGNS, reference)
    coarse, _ = signature_distance_squared(sig, target, resolution)
    fine, kind = signature_distance_squared(sig, target, 2*resolution-1)
    return fine, kind, abs(np.sqrt(fine)-np.sqrt(coarse))


def render_samples(v, noise, z, arms, phase, timepoints, *, scenario='amplitude_timing',
                   height_function=peak_heights):
    time = np.linspace(0, 1, timepoints)
    fine = np.linspace(0, 1, 8193)
    fine_basis = np.sqrt(2)*np.cos(np.pi*fine[:, None]*np.arange(1, 4))
    basis = np.sqrt(2)*np.cos(np.pi*time[:, None]*np.arange(1, 4))
    heights = np.stack([height_function(v, noise, arm, scenario=scenario) for arm in (0, 1)], axis=1)
    selected = heights[np.arange(len(v)), np.asarray(arms, int)]
    coefficients = phase*np.column_stack([.70*v[:, 0]+.75*arms,
                                          .45*v[:, 2]+.20*z[:, 0], .18*z[:, 1]])
    observed, exact_curves, latent = [], [], []
    for height, beta in zip(selected, coefficients):
        velocity = np.exp(fine_basis@beta); total = np.trapezoid(velocity, fine)
        gamma = np.interp(time, fine, cumulative_trapezoid(velocity, fine, initial=0)/total)
        derivative = bump_derivative(gamma, height)
        q = np.sign(derivative)*np.sqrt(np.abs(derivative)*np.exp(basis@beta)/total)
        observed.append(q); exact_curves.append(bump_curve(gamma, height))
        latent.append(bump_signature(height))
    observed = np.asarray(observed)
    return dict(time=time, observed=observed, exact_curves=np.asarray(exact_curves),
        reconstructed_curves=curves_from_srsf(observed, time), amplitudes=np.asarray(latent),
        heights=selected, potential_heights=heights, phase_coefficients=coefficients,
        signatures=[signature(q, time) for q in observed])


def make_data(n, *, seed, timepoints=121, phase_strength=.65, scenario='amplitude_timing'):
    rng = np.random.default_rng(seed)
    v = rng.uniform(-1, 1, (n, 3)); noise = rng.uniform(-1, 1, (n, 3))
    propensity = np.clip(expit(-.3+.4*v[:, 0]+1.5*v[:, 1]), .1, .9)
    treatment = rng.binomial(1, propensity).astype(float)
    z = rng.uniform(-1, 1, (n, 2))
    data = render_samples(v, noise, z, treatment, phase_strength, timepoints, scenario=scenario)
    data.update(covariates=v, treatment=treatment, propensity=propensity)
    if any(not np.array_equal(s, SIGNS) for s, _ in data['signatures']):
        raise ValueError('Observation grid lost an extremum. Increase timepoints; no case was discarded.')
    return data


def population_amplitudes(power, seed, *, scenario='amplitude_timing'):
    draws = 2*qmc.Sobol(6, scramble=True, seed=seed).random_base2(power)-1
    return [np.stack([bump_signature(h) for h in peak_heights(
        draws[:, :3], draws[:, 3:], arm, scenario=scenario)])
            for arm in (0, 1)]


def population_curves(power, seed, phase, timepoints, *, scenario='amplitude_timing'):
    draws = 2*qmc.Sobol(8, scramble=True, seed=seed).random_base2(power)-1
    return [render_samples(draws[:, :3], draws[:, 3:6], draws[:, 6:],
            np.full(len(draws), arm), phase, timepoints, scenario=scenario) for arm in (0, 1)]


def support_h1_bound():
    """Deterministic bound: each height <1.4 and bump sum <=1+tail."""
    tail = np.exp(-.25**2/(2*WIDTH**2))
    max_run_amplitude = np.sqrt(1.4*(1+tail))
    return intrinsic_h1(SIGNS, np.full(4, max_run_amplitude))


def candidate_grid(levels=7, bound=24., upper=UPPER):
    axis = np.linspace(0., upper, levels)
    grid = np.stack(np.meshgrid(*([axis]*4), indexing='ij'), axis=-1).reshape(-1, 4)
    return grid[np.array([intrinsic_h1(SIGNS, a) <= bound for a in grid])]


def grid_risks(grid, amplitudes, weights):
    values = np.empty(len(grid))
    for start in range(0, len(grid), 256):
        values[start:start+256] = np.asarray(weights) @ four_run_distances_squared(amplitudes, grid[start:start+256])
    return values


def fit_risk(amplitudes, weights, grid, bound=24., upper=UPPER, maxiter=200):
    """Grid plus every boundary face; retain the grid solution as a fallback.

    This is a feasible multistart numerical minimum, not a global certificate.
    Boundary faces matter because zero runs merge adjacent runs in the quotient.
    """
    weights = np.asarray(weights, float)
    if not np.isfinite(weights).all() or weights.sum() <= 1e-10:
        raise ValueError('Invalid normalized risk weights.')
    weights = weights/weights.sum()
    losses = grid_risks(grid, amplitudes, weights)
    best_index = int(np.argmin(losses)); best = grid[best_index].copy()
    best_risk = float(losses[best_index]); grid_best = best_risk
    candidates = [(best.copy(), best_risk)]
    solver_records = []
    def objective(a):
        return float(weights @ four_run_distances_squared(amplitudes, a)[:, 0])
    for mask in range(1, 16):
        active = np.array([bool(mask & (1 << j)) for j in range(4)])
        eligible = np.flatnonzero(np.all((grid > 0) == active, axis=1))
        if not len(eligible):
            continue
        indices = eligible[np.argsort(losses[eligible])[:(4 if mask == 15 else 1)]]
        for index in indices:
            def expand(z):
                a = np.zeros(4); a[active] = z
                return a
            fit = minimize(lambda z: objective(expand(z)), grid[index, active], method='SLSQP',
                bounds=[(1e-9, upper)]*int(active.sum()),
                constraints=[dict(type='ineq', fun=lambda z: bound-intrinsic_h1(SIGNS, expand(z)))],
                options=dict(maxiter=maxiter, ftol=1e-11))
            a = expand(fit.x)
            feasible = (np.isfinite(fit.fun) and np.isfinite(a).all() and
                        intrinsic_h1(SIGNS, a) <= bound+1e-8)
            solver_records.append(dict(mask=mask, success=bool(fit.success), feasible=bool(feasible),
                                       iterations=int(fit.nit)))
            if feasible:
                value = objective(a); candidates.append((a.copy(), value))
                if value < best_risk:
                    best, best_risk = a.copy(), value
    near = [a.tolist() for a, r in candidates if r <= best_risk+1e-8]
    return dict(amplitude=best.tolist(), risk=best_risk, grid_best_risk=grid_best,
        intrinsic_h1=intrinsic_h1(SIGNS, best), near_minimum_candidates=near,
        grid_to_refined_distance=float(np.sqrt(four_run_distances_squared(best, grid[best_index])[0, 0])),
        solver_runs=solver_records, global_optimum_certified=False)
