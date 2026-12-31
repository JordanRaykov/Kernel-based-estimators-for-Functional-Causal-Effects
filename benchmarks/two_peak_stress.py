"""Peak-height mixture and nonlinear treatment assignment."""
from copy import deepcopy
import numpy as np
from scipy.special import expit, erf
from scipy.stats import qmc
from sklearn.model_selection import StratifiedKFold
from . import two_peak as base
from .two_peak import SIGNS, WIDTH, four_run_distances_squared, intrinsic_h1, bump_signature
from .two_peak import UPPER as UPPER, candidate_grid as candidate_grid, fit_risk as fit_risk

SCENARIOS = ('broader_amplitude', 'nonlinear_assignment')
MIXTURE_PROBABILITY = .65
PEAK_COMPONENTS = np.array([[1.35, .25], [.25, 1.35]])


def nonlinear_feature(v):
    c = np.sqrt(np.pi)/(4*np.sqrt(12))*(erf(np.sqrt(12)*.65)+erf(np.sqrt(12)*1.35))
    return np.exp(-12*(v[:, 1]-.35)**2)-c


def peak_heights(v, noise, arm, *, scenario):
    if scenario not in SCENARIOS:
        raise ValueError(scenario)
    original = base.peak_heights(v, noise, arm)
    if scenario == 'nonlinear_assignment':
        return original
    theta = np.array([[1., 1.], [1.15, .80]])[arm]
    # noise[:,2] was unused in the original height model: no extra random draws.
    component = (noise[:, 2] >= 2*MIXTURE_PROBABILITY-1).astype(int)
    return theta*PEAK_COMPONENTS[component] + (original-theta)


def propensity(v, *, scenario):
    logit = -.3+.4*v[:, 0]+1.5*v[:, 1]
    if scenario == 'nonlinear_assignment':
        logit = logit+3*nonlinear_feature(v)+1.5*v[:, 0]*v[:, 1]
    elif scenario != 'broader_amplitude':
        raise ValueError(scenario)
    return np.clip(expit(logit), .1, .9)


def render_samples(v, noise, z, arms, phase, timepoints, *, scenario):
    return base.render_samples(v, noise, z, arms, phase, timepoints,
        scenario=scenario, height_function=peak_heights)


def make_data(n, *, seed, timepoints=121, phase_strength=.65, scenario):
    rng = np.random.default_rng(seed)
    v = rng.uniform(-1, 1, (n, 3)); noise = rng.uniform(-1, 1, (n, 3))
    treatment_rng = np.random.default_rng()
    treatment_rng.bit_generator.state = deepcopy(rng.bit_generator.state)
    # Preserve latent timing draws across assignment mechanisms.
    original_p = np.clip(expit(-.3+.4*v[:, 0]+1.5*v[:, 1]), .1, .9)
    rng.binomial(1, original_p)
    z = rng.uniform(-1, 1, (n, 2))
    p = propensity(v, scenario=scenario)
    x = treatment_rng.binomial(1, p).astype(float)
    result = render_samples(v, noise, z, x, phase_strength, timepoints, scenario=scenario)
    result.update(covariates=v, treatment=x, propensity=p,
                  latent_noise=noise, latent_phase=z)
    if any(not np.array_equal(s, SIGNS) for s, _ in result['signatures']):
        raise ValueError('Grid lost a sign run; increase timepoints. No case was discarded.')
    return result


def population_amplitudes(power, seed, *, scenario):
    v = 2*qmc.Sobol(6, scramble=True, seed=seed).random_base2(power)-1
    return [np.array([bump_signature(h) for h in peak_heights(v[:, :3], v[:, 3:], arm,
        scenario=scenario)]) for arm in (0, 1)]


def population_curves(power, seed, phase, timepoints, *, scenario):
    v = 2*qmc.Sobol(8, scramble=True, seed=seed).random_base2(power)-1
    return [render_samples(v[:, :3], v[:, 3:6], v[:, 6:], np.full(len(v), arm),
        phase, timepoints, scenario=scenario) for arm in (0, 1)]


def support_h1_bound():
    """Uniform conservative orbit-H1 bound covering both stress scenarios.

    On each half-domain the other bump is <= exp(-.25^2/(2 width^2)).
    Each excursion is bounded by the corresponding unshifted bump maximum.
    The height perturbations are <= .24 and .186, respectively. H1's
    positive-coordinate formula is increasing; maximize over mixture and arm.
    """
    tail = np.exp(-.25**2/(2*WIDTH**2))
    bounds = [base.support_h1_bound()]
    for theta in ([1., 1.], [1.15, .8]):
        for comp in PEAK_COMPONENTS:
            h = comp*np.array(theta)+[.24, .186]
            energy = h+tail*h[::-1]
            bounds.append(intrinsic_h1(SIGNS, np.sqrt(np.repeat(energy, 2))))
    return float(max(bounds))


def fit_flexible_propensity(x, v, lower=.02, upper=.98):
    """Marginal cubic splines and pairwise interactions, tuned by log loss."""
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import FunctionTransformer, SplineTransformer, StandardScaler
    from sklearn.model_selection import GridSearchCV
    from sklearn.linear_model import LogisticRegression
    # Transformation is refitted inside each CV training fold.
    features = ColumnTransformer([
        ('splines', SplineTransformer(n_knots=4, degree=3, include_bias=False,
                                     knots='uniform'), [0, 1, 2]),
        ('interactions', FunctionTransformer(pairwise_interactions), [0, 1, 2])])
    pipeline = Pipeline([('features', features), ('scale', StandardScaler()),
                         ('logit', LogisticRegression(max_iter=3000, tol=1e-8))])
    folds = min(5, int(np.bincount(np.asarray(x, int), minlength=2).min()))
    if folds < 2:
        raise ValueError('At least two observations per arm are needed for propensity CV.')
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=1701)
    fit = GridSearchCV(pipeline, {'logit__C': [.1, 1., 10., 100.]},
                      scoring='neg_log_loss', cv=cv, n_jobs=1, error_score='raise').fit(v, x)
    raw = fit.predict_proba(v)[:, 1]
    return np.clip(raw, lower, upper), dict(model='cubic marginal splines and pairwise interactions',
        cv_folds=folds, selected_C=float(fit.best_params_['logit__C']), cv_log_loss=float(-fit.best_score_),
        clipping=[lower, upper], fraction_clipped=float(np.mean((raw < lower)|(raw > upper))),
        sample_splitting='CV for tuning; final propensity refitted on all observations')


def pairwise_interactions(v):
    return np.column_stack([v[:, 0]*v[:, 1], v[:, 0]*v[:, 2], v[:, 1]*v[:, 2]])


def matching_diagnostics(amplitudes, center):
    a = np.asarray(amplitudes); b = np.asarray(center)
    ap = np.linalg.norm(a[:, [0, 2]], axis=1); an = np.linalg.norm(a[:, [1, 3]], axis=1)
    bp = np.linalg.norm(b[[0, 2]]); bn = np.linalg.norm(b[[1, 3]])
    correlations = np.column_stack([a@b, ap*bp+a[:, 3]*b[3], a[:, 0]*b[0]+an*bn,
                                   a[:, 0]*bp+an*b[3], ap*b[0]+a[:, 3]*bn])
    return dict(branch_counts=np.bincount(correlations.argmax(1), minlength=5).tolist(),
        non_diagonal_fraction=float(np.mean(correlations.argmax(1) != 0)),
        center_to_coordinate_mean=float(np.sqrt(four_run_distances_squared(b, a.mean(0))[0, 0])))
