"""Score each estimate against its own interventional target."""
from __future__ import annotations

import json
from .curve_fits import write_json

import numpy as np
import pandas as pd

from .two_peak import four_run_distances_squared
from .phase_centered import l2_error


def amplitude_contrast(reference):
    a, b = [np.asarray(arm['primary']['amplitude']) for arm in reference['arms']]
    # A common numerical minimizer is a selection from the identical center
    # sets; its zero contrast is not a claim of population uniqueness.
    if np.array_equal(a, b):
        return 0.
    return float(np.sqrt(four_run_distances_squared(a, b)[0, 0]))


def curve_contrast(reference, *, kind='phase_centered', variant='primary'):
    if kind == 'common_time':
        means = np.asarray(reference['means'] if variant == 'primary' else reference['repeat_means'])
    else:
        means = np.asarray([arm[variant]['curve'] for arm in reference['arms']])
    return means[1]-means[0]


def contrast_rows(record, amplitude, common, phase):
    first = record['rows'][0]
    base = {k: first[k] for k in ['scenario', 'n', 'replication', 'seed', 'phase']}
    reference = amplitude_contrast(amplitude)
    rows = []
    groups = {}
    for fit in record['quotient_optimization']:
        groups.setdefault((fit['method'], fit['ridge']), {})[fit['arm']] = fit['amplitude']
    for (method, ridge), arms in groups.items():
        if set(arms) != {0, 1}:
            raise ValueError('Both intervention arm fits are required for a contrast.')
        estimate = float(np.sqrt(four_run_distances_squared(arms[0], arms[1])[0, 0]))
        rows.append(dict(base, method=method, ridge_label='CV' if method.endswith('(CV)') else ('not applicable' if ridge is None else f'{ridge:g}'),
            target='restricted amplitude-center distance', error_metric='absolute scalar FR-contrast error',
            reference_value=reference, estimate_value=estimate, error=abs(estimate-reference)))
    time = np.asarray(common['time'])
    for method, curves in record['common_time_estimates'].items():
        curves = np.asarray(curves)
        estimate = curves[1]-curves[0]
        truth = curve_contrast(common, kind='common_time')
        rows.append(dict(base, method=method, ridge_label='not applicable', target='common-time effect curve',
            error_metric='L2 error against own curve reference',
            reference_value=l2_error(truth, np.zeros_like(truth), time),
            estimate_value=l2_error(estimate, np.zeros_like(estimate), time),
            error=l2_error(estimate, truth, time)))
    for key, method in [('phase_centered_fits', 'Phase-centred IPW (curve)'),
                        ('phase_centered_spline_fits', 'Phase-centred spline IPW (curve)')]:
        if key not in record:
            continue
        fits = record[key]
        estimate = np.asarray(fits[1]['curve'])-np.asarray(fits[0]['curve'])
        truth = curve_contrast(phase)
        rows.append(dict(base, method=method, ridge_label='not applicable',
            target='phase-centered effect curve', error_metric='L2 error against own curve reference',
            reference_value=l2_error(truth, np.zeros_like(truth), time),
            estimate_value=l2_error(estimate, np.zeros_like(estimate), time),
            error=l2_error(estimate, truth, time),
            shape_and_phase_converged=all(f['shape_converged'] and f['phase']['converged'] for f in fits)))
    return rows


def summarize(root, folders, extended):
    """Average arm errors within a replication before computing Monte Carlo summaries."""
    rows, contrasts, refs, tuning = [], [], [], []
    for folder in folders:
        amplitude = json.loads((folder/'amplitude_population_reference.json').read_text())
        config = json.loads((folder/'configuration.json').read_text())['settings']
        for p in config['phase_strengths']:
            common = json.loads((folder/f'common_population_p{p:g}.json').read_text())
            phase = json.loads((folder/f'phase_centered_population_p{p:g}.json').read_text())
            for arm, ref in enumerate(phase['arms']):
                refs.append(dict(scenario=config['scenario'], phase=p, arm=arm,
                    amplitude_qmc_change=amplitude['arms'][arm]['qmc_reference_change'],
                    amplitude_grid_change=amplitude['arms'][arm]['grid_reference_change'],
                    **{k:v for k,v in ref.items() if k.endswith(('_change', '_converged'))}))
            for n in config['sample_sizes']:
                for r in range(config['replications']):
                    case = json.loads((folder/'cases'/f'case_n{n}_r{r}_p{p:g}.json').read_text())
                    rows.extend(case['rows'])
                    contrasts.extend(contrast_rows(case, amplitude, common, phase))
                    if extended:
                        scores = case['tuning']['quotient']
                        tuning.append(dict(scenario=config['scenario'], n=n, phase=p, replication=r,
                            selected_ridge=scores['selected_ridge'],
                            **{f'cv_mse_{v:g}':s for v,s in zip(scores['ridge_grid'], scores['cv_mse'])}))
    frame = pd.DataFrame(rows)
    keys = ['scenario', 'n', 'phase', 'replication', 'method', 'target', 'ridge_label']
    frame['ridge_label'] = frame.regularization.map(lambda r: 'not applicable' if pd.isna(r) else f'{r:g}')
    if extended:
        frame.loc[frame.regularization.isna(), 'ridge_label'] = 'none'
        frame.loc[frame.method.str.endswith('(CV)'), 'ridge_label'] = 'CV'
    if not np.isfinite(frame.amplitude_reference_error).all() or not (frame.groupby(keys).size()==2).all():
        raise ValueError('Expected two finite arm-level errors per fit.')
    metrics = ['amplitude_reference_error', 'common_time_arm_error', 'phase_centered_arm_error',
               'risk_gap_vs_grid', 'orbit_constraint_violation']
    centers = frame.groupby(keys, as_index=False)[metrics].mean()
    contrasts = pd.DataFrame(contrasts)
    pd.DataFrame(refs).to_csv(root/'population_reference_diagnostics.csv', index=False)
    curves = frame[frame.method.str.startswith('Phase-centred')]
    curves.groupby(['scenario','n','phase','method'])[['shape_converged','phase_converged']].agg(
        ['count','mean']).to_csv(root/'phase_centered_convergence.csv')
    quotient = frame[frame.target=='restricted four-run amplitude center']
    audit = dict(quotient_arm_fits=len(quotient), constraint_violations=int(quotient.orbit_constraint_violation.sum()),
                 max_risk_gap_vs_grid=float(quotient.risk_gap_vs_grid.max()), max_h1=float(quotient.intrinsic_h1.max()),
                 shape_failures=int((curves.shape_converged==False).sum()), phase_failures=int((curves.phase_converged==False).sum()))
    write_json(root/'audit.json', audit)
    if not extended:
        centers.to_csv(root/'replication_results.csv', index=False)
        contrasts.to_csv(root/'target_contrast_replications.csv', index=False)
    else:
        cv = root/'cv'
        pd.DataFrame(tuning).to_csv(cv/'cv_tuning.csv', index=False)
        centers[centers.ridge_label=='CV'].to_csv(cv/'cv_center_replications.csv', index=False)
        contrasts[contrasts.ridge_label=='CV'].to_csv(cv/'cv_contrast_replications.csv', index=False)
        centers[(centers.scenario!='timing_only') & (centers.ridge_label!='CV')].to_csv(
            root/'stress/stress_replications.csv', index=False)
        contrasts[(contrasts.scenario=='timing_only') & (contrasts.ridge_label!='CV')].to_csv(
            root/'timing/target_contrast_replications.csv', index=False)
        summary = contrasts[contrasts.scenario!='timing_only'].groupby(
            ['scenario','n','phase','method','target']).error.agg(error_count='count',error_mean='mean',error_mcse='sem')
        summary.to_csv(root/'stress/stress_contrast_summary.csv')
    per_scenario = len(config['sample_sizes'])*config['replications']*len(config['phase_strengths'])
    counts = {'cv':len(tuning), 'stress':2*per_scenario, 'timing':per_scenario} if extended else {'':per_scenario}
    for folder, count in counts.items():
        write_json(root/folder/'completion.json', dict(status='complete', expected_cases=count,
                                                       completed_cases=count, failed_cases=0))
