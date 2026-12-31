"""Sign runs, Sobolev norms and quotient distances for scalar curves."""
from __future__ import annotations

import numpy as np
from numba import njit
from sklearn.linear_model import LogisticRegression



def fit_propensity(treatment, covariates, lower=.02, upper=.98):
    treatment = np.asarray(treatment)
    if not np.array_equal(np.unique(treatment), [0, 1]):
        raise ValueError('Both treatment arms are required; no replication was discarded.')
    if not 0 < lower < upper < 1:
        raise ValueError('Propensity bounds must satisfy 0 < lower < upper < 1.')
    model = LogisticRegression(penalty=None, max_iter=5000, tol=1e-8).fit(covariates, treatment)
    raw = model.predict_proba(covariates)[:, 1]
    fitted = np.clip(raw, lower, upper)
    diagnostics = dict(fitted_propensity_min=float(fitted.min()),
        fitted_propensity_max=float(fitted.max()),
        fitted_propensity_clipped_fraction=float(np.mean(fitted != raw)),
        fitted_propensity_iterations=int(model.n_iter_.max()),
        fitted_propensity_converged=bool(model.n_iter_.max() < model.max_iter))
    return fitted, diagnostics


def normalized_ipw(treatment, propensity, arm):
    """Nonnegative Hajek weights with an explicit empty-arm check."""
    treatment, propensity = np.asarray(treatment), np.asarray(propensity)
    if arm not in (0, 1) or np.any((propensity <= 0) | (propensity >= 1)):
        raise ValueError('Use arm 0 or 1 and propensities strictly between zero and one.')
    weights = (treatment == arm)/np.where(arm == 1, propensity, 1-propensity)
    if weights.sum() <= 0:
        raise ValueError('Empty treatment arm; no replication was discarded.')
    return weights/weights.sum()


def clean_signature(signs, amplitudes):
    ss, ee = [], []
    for sign, amplitude in zip(signs, amplitudes):
        if amplitude <= 0:
            continue
        sign = int(np.sign(sign))
        if ss and ss[-1] == sign:
            ee[-1] += float(amplitude)**2
        else:
            ss.append(sign); ee.append(float(amplitude)**2)
    return np.asarray(ss, dtype=int), np.sqrt(ee)


def signature(q, time):
    """Exact signed-run energies of the piecewise-linear SRSF interpolant."""
    q, time = np.asarray(q), np.asarray(time)
    signs, energies = [], []
    for j, width in enumerate(np.diff(time)):
        left, right = float(q[j]), float(q[j+1])
        parts = [(left, right, width)]
        if left * right < 0:
            fraction = abs(left)/(abs(left)+abs(right))
            parts = [(left, 0., width*fraction), (0., right, width*(1-fraction))]
        for a, b, h in parts:
            sign = int(np.sign(a+b))
            if sign == 0:
                continue
            energy = h*(a*a+a*b+b*b)/3
            if signs and signs[-1] == sign:
                energies[-1] += energy
            else:
                signs.append(sign); energies.append(energy)
    return np.asarray(signs, dtype=int), np.sqrt(energies)


def intrinsic_h1(signs, amplitudes):
    """Minimum H1 norm, allowing free endpoints on the outer runs."""
    signs, a = clean_signature(signs, amplitudes)
    if len(a) <= 1:
        return float(np.linalg.norm(a))
    eigen = np.full(len(a), np.pi**2)
    eigen[[0, -1]] = np.pi**2/4
    return float(np.sqrt(a@a + np.cbrt(eigen*a*a).sum()**3))


def canonical_srsf(signs, amplitudes, time):
    """Evaluate an H1-minimizing representative of a finite-sign-run orbit."""
    signs, a = clean_signature(signs, amplitudes)
    time = np.asarray(time)
    # Numerical integration of a warp can return 1 + O(machine epsilon).
    # Preserve the nonzero endpoint instead of dropping it outside the mask.
    tolerance = 64*np.finfo(float).eps
    time = np.where((time > 1) & (time <= 1+tolerance), 1., time)
    time = np.where((time < 0) & (time >= -tolerance), 0., time)
    if len(a) == 0:
        return np.zeros_like(time)
    if len(a) == 1:
        return np.full_like(time, signs[0]*a[0])
    eigen = np.full(len(a), np.pi**2)
    eigen[[0, -1]] = np.pi**2/4
    lengths = np.cbrt(eigen*a*a)
    lengths /= lengths.sum()
    edges = np.r_[0., np.cumsum(lengths)]; edges[-1] = 1.
    result = np.zeros_like(time)
    for j, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (time >= left) & (time <= right)
        u = np.clip((time[mask]-left)/(right-left), 0, 1)
        if j == 0:
            shape = np.cos(np.pi*u/2)
        elif j == len(a)-1:
            shape = np.sin(np.pi*u/2)
        else:
            shape = np.sin(np.pi*u)
        result[mask] = signs[j]*a[j]*np.sqrt(2/(right-left))*shape
    return result


def three_run_distances_squared(a, b):
    """Exact full-quotient losses for +,-,+ sign-run amplitude vectors.

    An optimal matching either matches the middle negative runs (forcing
    diagonal positive matching), or skips their overlap and matches pooled
    positive variation. Zero amplitudes are allowed as orbit-closure limits.
    """
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    diagonal = a @ b.T
    pooled = np.linalg.norm(a[:, [0, 2]], axis=1)[:, None] * np.linalg.norm(
        b[:, [0, 2]], axis=1)[None, :]
    return np.maximum(0., (a*a).sum(1)[:, None]+(b*b).sum(1)[None, :]
                      -2*np.maximum(diagonal, pooled))


def raw_h1(q, time):
    h = np.diff(time); q = np.asarray(q)
    return float(np.sqrt(np.sum(h*(q[:-1]**2+q[:-1]*q[1:]+q[1:]**2)/3)
                         +np.sum(np.diff(q)**2/h)))


def _step_representation(signs, a, resolution):
    signs, a = clean_signature(signs, a)
    total = float(a@a)
    if total == 0:
        return np.array([0., 1.]), np.array([0.])
    knots = np.r_[0., np.cumsum(a*a)/total]; knots[-1] = 1.
    edges = np.unique(np.r_[np.linspace(0, 1, resolution), knots])
    middle = (edges[1:]+edges[:-1])/2
    values = np.sqrt(total)*signs[np.minimum(np.searchsorted(knots, middle,
                                      side='right')-1, len(signs)-1)]
    return edges, values


@njit(cache=True)
def _elastic_correlation(x, q, y, p, steps):
    """Global optimum on this finite monotone-path graph; exact edge integrals."""
    nr, nc = len(x), len(y)
    best = np.zeros((nr, nc))
    for i in range(1, nr):
        for j in range(1, nc):
            value = max(best[i-1, j], best[i, j-1])
            for step in steps:
                di, dj = step[0], step[1]
                if i < di or j < dj:
                    continue
                i0, j0 = i-di, j-dj
                dx, dy = x[i]-x[i0], y[j]-y[j0]
                ii, jj, u, integral = i0, j0, 0., 0.
                while ii < i and jj < j:
                    ux = (x[ii+1]-x[i0])/dx
                    uy = (y[jj+1]-y[j0])/dy
                    nxt = min(ux, uy)
                    integral += (nxt-u)*q[ii]*p[jj]
                    u = nxt
                    if ux <= uy+1e-13:
                        ii += 1
                    if uy <= ux+1e-13:
                        jj += 1
                value = max(value, best[i0, j0]+np.sqrt(dx*dy)*integral)
            best[i, j] = value
    return best[-1, -1]


def signature_distance_squared(sig1, sig2, resolution=81):
    s, a = clean_signature(*sig1); t, b = clean_signature(*sig2)
    if not len(a) or not len(b):
        return float(a@a+b@b), 'exact_zero'
    if np.array_equal(s, [1, -1, 1]) and np.array_equal(t, [1, -1, 1]):
        return float(three_run_distances_squared(a, b)[0, 0]), 'exact_three_run'
    if len(a) == len(b) == 1:
        value = (a[0]-b[0])**2 if s[0] == t[0] else a[0]**2+b[0]**2
        return float(value), 'exact_one_run'
    # A one-sign curve can match all variation with its sign, skipping the rest.
    if len(a) == 1:
        corr = a[0]*np.linalg.norm(b[t == s[0]])
        return max(0., float(a@a+b@b-2*corr)), 'exact_one_vs_many'
    if len(b) == 1:
        return signature_distance_squared((t, b), (s, a), resolution)
    x, q = _step_representation(s, a, resolution)
    y, p = _step_representation(t, b, resolution)
    reach = min(24, max(6, int(np.sqrt(resolution))))
    steps = np.array([(i, j) for i in range(1, reach+1) for j in range(1, reach+1)
                      if np.gcd(i, j) == 1], dtype=np.int64)
    corr = _elastic_correlation(x, q, y, p, steps)
    return max(0., float(a@a+b@b-2*corr)), 'elastic_dp'
