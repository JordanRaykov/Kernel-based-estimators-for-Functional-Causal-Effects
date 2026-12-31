"""Two-peak simulations with constrained Fisher–Rao means and phase-centered curves."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from . import two_peak as design, two_peak_stress as stress
from .curve_fits import common_time_fits, fit_record, write_json, SOURCE_FILES
from .estimators import CausalKernelWeights
from .nonmonotone import signature, intrinsic_h1, fit_propensity, normalized_ipw
from .phase_centered import curve_srsf, cell_signature, elastic_curve_mean, l2_error
from .two_peak_cv import select_ridge, RIDGES, FOLD_SEED
from .two_peak_targets import summarize

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenario', choices=(*design.SCENARIOS, 'extended'), default='amplitude_timing')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--quick', action='store_true')
    p.add_argument('--plot-only', action='store_true')
    p.add_argument('--source', nargs=3, type=Path, metavar=('STRESS', 'TIMING', 'CV'))
    a = p.parse_args(argv)
    if a.workers < 1:
        p.error('Use at least one worker.')
    if a.source and not (a.plot_only and a.scenario == 'extended'):
        p.error('Use --source with --plot-only for Figures 2 and 3.')
    names = {'amplitude_timing': 'two_peak_comparison', 'extended': 'two_peak_manuscript',
             'timing_only': 'two_peak_timing_only'}
    if a.output_dir is None:
        a.output_dir = ROOT / 'results' / (names[a.scenario] + ('_quick' if a.quick else ''))
    a.sample_sizes = [100, 250, 300] if a.scenario == 'extended' else [100, 300]
    a.replications, a.timepoints, a.phase_strengths = 100, 121, [0., .65]
    a.seed, a.bound, a.regularizations = 20261111, 24., [.01, .0001]
    a.grid_levels, a.reference_grid_levels, a.distance_resolution = 7, 9, 81
    a.population_power, a.common_reference_power = 12, 12
    a.curve_reference_power, a.curve_check_power = 10, 6
    a.curve_reference_maxiter, a.curve_reference_starts = 400, 3
    a.curve_maxiter = 40 if a.scenario == 'amplitude_timing' else 400
    a.curve_starts, a.curve_dp_step = 2, 4
    if a.quick:
        a.sample_sizes, a.replications, a.timepoints = [20], 2, 61
        a.grid_levels, a.reference_grid_levels, a.distance_resolution = 3, 5, 31
        a.population_power, a.common_reference_power = 6, 5
        a.curve_reference_power, a.curve_check_power = 3, 2
        a.curve_reference_maxiter, a.curve_reference_starts = 5, 1
        a.curve_maxiter, a.curve_starts = 4, 1
    return a


def amplitude_reference(a, output, *, design=design):
    path = output/'amplitude_population_reference.json'
    if path.exists():
        draws = np.load(output/'amplitude_population_draws.npz')
        return json.loads(path.read_text()), draws['primary']
    primary = np.asarray(design.population_amplitudes(a.population_power, a.seed+7821, scenario=a.scenario))
    repeat = np.asarray(design.population_amplitudes(a.population_power, a.seed+7822, scenario=a.scenario))
    if a.scenario == 'timing_only':
        if not (np.array_equal(primary[0], primary[1]) and np.array_equal(repeat[0], repeat[1])):
            raise RuntimeError('Timing-only intervention laws must have identical amplitude draws.')
    coarse = design.candidate_grid(a.grid_levels, a.bound)
    grid = np.unique(np.vstack([coarse, design.candidate_grid(a.reference_grid_levels, a.bound)]), axis=0)
    arms = []
    for arm in (0, 1):
        if arm == 1 and a.scenario == 'timing_only':
            # Identical laws share one numerical center selection.
            arms.append(deepcopy(arms[0]))
            continue
        w = np.full(primary.shape[1], 1/primary.shape[1])
        main = design.fit_risk(primary[arm], w, grid, a.bound)
        other = design.fit_risk(repeat[arm], w, grid, a.bound)
        small = design.fit_risk(primary[arm], w, coarse, a.bound)
        arms.append(dict(primary=main, repeat=other, coarse_grid=small,
            qmc_reference_change=float(np.sqrt(design.four_run_distances_squared(
                main['amplitude'], other['amplitude'])[0, 0])),
            grid_reference_change=float(np.sqrt(design.four_run_distances_squared(
                main['amplitude'], small['amplitude'])[0, 0]))))
    result = dict(target='bounded four-run quotient-risk minimizer, computed numerically',
        candidate_class='a in [0,1.6]^4 with minimum orbit H1 norm <= bound',
        signs=design.SIGNS.tolist(), bound=a.bound, upper=design.UPPER, scenario=a.scenario,
        common_arm_reference=(a.scenario == 'timing_only'),
        amplitude_contrast_reference=(0. if a.scenario == 'timing_only' else float(np.sqrt(
            design.four_run_distances_squared(arms[0]['primary']['amplitude'],
                                             arms[1]['primary']['amplitude'])[0, 0]))),
        population_draws=primary.shape[1], grid_candidates=len(grid), arms=arms,
        deterministic_support_h1_bound=design.support_h1_bound(),
        support_within_bound=bool(design.support_h1_bound() <= a.bound),
        unrestricted_center_or_uniqueness_certified=False)
    np.savez_compressed(output/'amplitude_population_draws.npz', primary=primary, repeat=repeat)
    write_json(path, result)
    return result, primary


def common_reference(a, phase, output, *, design=design):
    path = output/f'common_population_p{phase:g}.json'
    if path.exists():
        return json.loads(path.read_text())
    primary = design.population_curves(a.common_reference_power, a.seed+390001, phase, a.timepoints,
                                     scenario=a.scenario)
    repeat = design.population_curves(a.common_reference_power, a.seed+390002, phase, a.timepoints,
                                    scenario=a.scenario)
    t = primary[0]['time']
    # Exact underlying curves on the evaluation grid: reconstruction error is included.
    means = np.array([r['exact_curves'].mean(0) for r in primary])
    other = np.array([r['exact_curves'].mean(0) for r in repeat])
    reconstructed = np.array([r['reconstructed_curves'].mean(0) for r in primary])
    result = dict(time=t.tolist(), means=means.tolist(), repeat_means=other.tolist(),
        reconstructed_means=reconstructed.tolist(), draws=2**a.common_reference_power, scenario=a.scenario,
        target='mean of underlying potential curves, evaluated at the observation grid',
        arm_reference_changes=[l2_error(means[j], other[j], t) for j in (0, 1)],
        reconstruction_mean_changes=[l2_error(means[j], reconstructed[j], t) for j in (0, 1)],
        effect_reference_change=l2_error(means[1]-means[0], other[1]-other[0], t))
    write_json(path, result)
    return result


def cached_curve_fit(path, curves, time, *, weights=None, maxiter=400, starts=3, step=4, seed=1):
    if path.exists():
        return json.loads(path.read_text())
    fit = elastic_curve_mean(curves, time, weights, maxiter=maxiter, starts=starts,
                             max_step=step, seed=seed)
    record = fit_record(fit)
    write_json(path, record)
    return record


def phase_reference(a, phase, output, *, design=design):
    path = output/f'phase_centered_population_p{phase:g}.json'
    if path.exists():
        return json.loads(path.read_text())
    folder = output/'reference_fits'; folder.mkdir(exist_ok=True)
    primary = design.population_curves(a.curve_reference_power, a.seed+290001, phase, a.timepoints,
                                     scenario=a.scenario)
    repeat = design.population_curves(a.curve_reference_power, a.seed+290002, phase, a.timepoints,
                                    scenario=a.scenario)
    fine = design.population_curves(a.curve_check_power, a.seed+290001, phase, 2*a.timepoints-1,
                                  scenario=a.scenario)
    checks = 2**a.curve_check_power; t = primary[0]['time']; arms = []
    settings = dict(maxiter=a.curve_reference_maxiter, starts=a.curve_reference_starts,
                    step=a.curve_dp_step, seed=a.seed+290001)
    for arm in (0, 1):
        prefix = f'phase{phase:g}_arm{arm}'
        def fit(name, curves, time=t, **extra):
            result = cached_curve_fit(folder/f'{prefix}_{name}.json', curves, time, **dict(settings, **extra))
            return result
        curves = primary[arm]['reconstructed_curves']
        main = fit('primary', curves)
        other = fit('repeat', repeat[arm]['reconstructed_curves'])
        half = fit('half', curves[:len(curves)//2])
        coarse = fit('coarse_check', curves[:checks])
        finer = fit('fine_check', fine[arm]['reconstructed_curves'], fine[arm]['time'])
        richer = fit('path_check', curves[:checks], step=2*a.curve_dp_step)
        records = dict(primary=main, repeat=other, half=half, coarse_check=coarse,
                       fine_check=finer, path_check=richer)
        arms.append(dict(records,
            scramble_curve_change=l2_error(main['curve'], other['curve'], t),
            half_sample_curve_change=l2_error(main['curve'], half['curve'], t),
            grid_curve_change=l2_error(coarse['curve'], np.interp(t, fine[arm]['time'], finer['curve']), t),
            path_family_curve_change=l2_error(coarse['curve'], richer['curve'], t),
            all_reference_fits_converged=all(r['shape_converged'] and r['phase']['converged'] for r in records.values())))
    result = dict(time=t.tolist(), phase=phase, arms=arms, draws=2**a.curve_reference_power,
        scenario=a.scenario,
        target='numerical phase-centered intervention-law curve using the full three-stage estimator',
        reference_grid_points=a.timepoints, max_dp_step=a.curve_dp_step,
        reference_maxiter=a.curve_reference_maxiter, exact_global_population_target_certified=False)
    write_json(path, result)
    return result


def amplitude_score(sig, arm, reference, population, resolution):
    main = reference['arms'][arm]['primary']
    squared, kind, change = design.distance_to_reference(sig, main['amplitude'], resolution)
    candidates = main['near_minimum_candidates']
    near_error = min(np.sqrt(design.distance_to_reference(sig, c, resolution)[0]) for c in candidates)
    embedded = design.embed_signature(sig)
    excess = None
    if embedded is not None:
        # This risk difference can be negative for a better or out-of-class candidate.
        excess = float(design.four_run_distances_squared(population[arm], embedded).mean()-main['risk'])
    h1 = intrinsic_h1(*sig)
    return dict(amplitude_reference_error=float(np.sqrt(squared)),
        numerical_reference_set_error=float(near_error), distance_evaluation=kind,
        distance_resolution_change=float(change), intrinsic_h1=float(h1),
        orbit_constraint_violation=bool(h1 > reference['bound']+1e-8),
        four_run_box_feasible=bool(embedded is not None and np.max(embedded) <= reference['upper']+1e-8),
        population_risk_minus_reference=excess, sign_runs=len(sig[0]),
        signature_signs=np.asarray(sig[0]).tolist(), signature_amplitudes=np.asarray(sig[1]).tolist())


def phase_fit(a, data, weights, seed):
    def fit(limit):
        return fit_record(elastic_curve_mean(
            data['reconstructed_curves'], data['time'], weights, maxiter=limit,
            starts=a.curve_starts, max_step=a.curve_dp_step, seed=seed))

    result = fit(a.curve_maxiter)
    # Only capped baseline fits were repeated from their original starts.
    if a.scenario == 'amplitude_timing' and not (result['shape_converged'] and result['phase']['converged']):
        result = fit(400)
        if not (result['shape_converged'] and result['phase']['converged']):
            raise RuntimeError(f'Baseline phase-centered fit did not converge for seed {seed}.')
    return result


def run_case(job):
    a, folder, n, rep, phase = job
    path = folder / 'cases' / f'case_n{n}_r{rep}_p{phase:g}.json'
    if path.exists():
        return
    seed = a.seed + 100003*rep + 17*n
    model = stress if a.scenario in stress.SCENARIOS else design
    data = model.make_data(n, seed=seed, timepoints=a.timepoints,
                           phase_strength=phase, scenario=a.scenario)
    x, v, t = data['treatment'], data['covariates'], data['time']
    observed = np.stack([values for _, values in data['signatures']])
    grid = design.candidate_grid(a.grid_levels, a.bound)
    common, tuning = common_time_fits(data, seed, a.quick)
    baseline = a.scenario == 'amplitude_timing'
    if baseline:
        ridges = a.regularizations
    else:
        ridge, tuning['quotient'] = select_ridge(x, v, observed, bound=a.bound)
        ridges = [ridge]

    probability, tuning['IPW'] = fit_propensity(x, v)
    propensities = {'IPW': probability}
    if model is stress:
        propensities['Spline IPW'], tuning['Spline IPW'] = stress.fit_flexible_propensity(x, v)
    weights = [(name, None, np.stack([normalized_ipw(x, p, arm) for arm in (0, 1)]))
               for name, p in propensities.items()]
    for ridge in ridges:
        krr = CausalKernelWeights(ridge, 'binary').fit(x, v)
        weights.append(('KRR', ridge, krr.weights_many(np.array([0., 1.]), normalize=True)))

    # All tuning precedes evaluation against the numerical population references.
    amplitude = read(folder / 'amplitude_population_reference.json')
    population = np.load(folder / 'amplitude_population_draws.npz')['primary']
    common_ref = np.asarray(read(folder / f'common_population_p{phase:g}.json')['means'])
    phase_ref = read(folder / f'phase_centered_population_p{phase:g}.json')
    phase_means = np.array([r['primary']['curve'] for r in phase_ref['arms']])
    rows, optimization, centered = [], [], {}
    base = dict(scenario=a.scenario, n=n, replication=rep, seed=seed, phase=phase)
    def add(method, arm, sig, target, ridge=None, **extra):
        score = amplitude_score(sig, arm, amplitude, population, a.distance_resolution)
        rows.append(dict(base, method=method, arm=arm, regularization=ridge, target=target,
                         **score, **extra))

    for method, curves in common.items():
        for arm, curve in enumerate(curves):
            add(method, arm, cell_signature(curve_srsf(curve, t), t), 'common-time mean curve',
                common_time_arm_error=l2_error(curve, common_ref[arm], t))

    for name, ridge, pair in weights:
        suffix = ' (CV)' if name == 'KRR' and not baseline else ''
        for arm, w in enumerate(pair):
            if abs(w.sum()-1) > 1e-9:
                raise ValueError('Unnormalized causal weights.')
            fit = design.fit_risk(observed, w, grid, a.bound)
            center = fit['amplitude']
            risk = float(w @ design.four_run_distances_squared(observed, center)[:, 0])
            if (not np.isclose(risk, fit['risk'], atol=1e-10, rtol=1e-10)
                or risk > fit['grid_best_risk'] + 1e-10 or fit['intrinsic_h1'] > a.bound + 1e-8
                or min(center) < -1e-8 or max(center) > design.UPPER + 1e-8):
                raise ValueError(f'Check quotient fit in {path}, {name}, arm {arm}')
            method = name + ' quotient' + suffix
            optimization.append(dict(method=method, ridge=ridge, arm=arm, **fit))
            add(method, arm, design.clean_signature(design.SIGNS, center),
                'restricted four-run amplitude center', ridge, empirical_risk=risk,
                risk_gap_vs_grid=fit['risk']-fit['grid_best_risk'],
                negative_weights=int(np.sum(w < -1e-12)))
            if name != 'Spline IPW':
                add(name+' unregistered SRSF'+suffix, arm, signature(w @ data['observed'], t),
                    'unregistered SRSF mean', ridge)

        if name == 'IPW' or (name == 'Spline IPW' and a.scenario == 'nonlinear_assignment'):
            key = 'phase_centered_fits' if name == 'IPW' else 'phase_centered_spline_fits'
            method = 'Phase-centred IPW (curve)' if name == 'IPW' else 'Phase-centred spline IPW (curve)'
            centered[key] = [phase_fit(a, data, w, seed+arm) for arm, w in enumerate(pair)]
            for arm, fit in enumerate(centered[key]):
                curve = np.asarray(fit['curve'])
                add(method, arm, cell_signature(curve_srsf(curve, t), t), 'phase-centered curve',
                    phase_centered_arm_error=l2_error(curve, phase_means[arm], t),
                    shape_converged=fit['shape_converged'], phase_converged=fit['phase']['converged'])
    write_json(path, dict(rows=rows, tuning=tuning, quotient_optimization=optimization,
                          common_time_estimates={k:v.tolist() for k,v in common.items()}, **centered))


def prepare(job):
    a, folder = job
    model = stress if a.scenario in stress.SCENARIOS else design
    amplitude_reference(a, folder, design=model)
    for phase in a.phase_strengths:
        common_reference(a, phase, folder, design=model)
        phase_reference(a, phase, folder, design=model)


def config(folder, settings, digest):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'configuration.json'
    values = dict(settings=settings, code_sha256=digest)
    if path.exists() and read(path) != values:
        raise ValueError('Changed code/settings. Choose a new output directory.')
    write_json(path, values)


def simulate(a, root):
    extended = a.scenario == 'extended'
    scenarios = [*stress.SCENARIOS, 'timing_only'] if extended else [a.scenario]
    files = SOURCE_FILES + ['two_peak.py', 'run_two_peak.py', 'two_peak_stress.py',
                            'two_peak_targets.py', 'two_peak_cv.py']
    digest = hashlib.sha256(b''.join(Path(__file__).with_name(f).read_bytes() for f in files)).hexdigest()
    settings = {k:v for k,v in vars(a).items() if k not in ['output_dir','workers','source','plot_only']}
    if extended:
        config(root/'stress', dict(settings, scenarios=list(stress.SCENARIOS)), digest)
        cv = root/'cv'
        cv.mkdir(exist_ok=True)
        cv_config = dict(settings, scenarios=scenarios, ridge_grid=list(RIDGES), fold_seed=FOLD_SEED)
        path = cv/'configuration.json'
        if path.exists() and read(path) != cv_config:
            raise ValueError('CV settings changed. Choose a new output directory.')
        write_json(path, cv_config)

    preparations, cases = [], []
    for scenario in scenarios:
        options = deepcopy(a)
        options.scenario = scenario
        if scenario == 'broader_amplitude' and not a.quick:
            options.curve_starts = options.curve_reference_starts = 8
        folder = root
        if extended:
            folder = root/'timing' if scenario == 'timing_only' else root/'stress'/scenario
        config(folder, dict(settings, scenario=scenario, curve_starts=options.curve_starts,
               curve_reference_starts=options.curve_reference_starts), digest)
        (folder/'cases').mkdir(exist_ok=True)
        preparations.append((options, folder))
        cases.extend((options, folder, n, r, phase) for n in a.sample_sizes
                     for r in range(a.replications) for phase in a.phase_strengths)

    with ProcessPoolExecutor(max_workers=a.workers, initializer=threadpool_limits,
                             initargs=(1,)) as pool:
        list(pool.map(prepare, preparations))
        for i, _ in enumerate(pool.map(run_case, cases), 1):
            if i % 20 == 0 or i == len(cases):
                print(f'Two-peak samples fitted: {i}/{len(cases)}', flush=True)
    summarize(root, [f for _, f in preparations], extended)


def main(argv=None):
    a = arguments(argv)
    root = a.output_dir.resolve()
    if not a.plot_only:
        simulate(a, root)
    from .two_peak_figures import plot_figures, plot_baseline
    if a.scenario == 'extended':
        plot_figures(root, a.source)
    elif a.scenario == 'amplitude_timing':
        plot_baseline(root)


if __name__ == '__main__':
    main()
