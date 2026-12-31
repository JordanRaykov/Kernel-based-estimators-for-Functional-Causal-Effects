"""Manuscript Figures 2, 3 and S7 and Table S4."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from .synthetic_style import (
    INK,
    QUOTIENT_COLORS,
    QUOTIENT_MARKERS,
    quotient_box_style,
    median_symbol,
    quotient_key,
)


def read(path):
    return json.loads(path.read_text())


def discrepancy(folder, phase, resolution=81):
    """Distance between the phase-centered and restricted amplitude population targets."""
    from .phase_centered import cell_signature, curve_srsf
    from .two_peak import distance_to_reference

    amplitude = read(folder / 'amplitude_population_reference.json')
    reference = read(folder / f'phase_centered_population_p{phase:g}.json')
    t = np.asarray(reference['time'])
    errors = []
    for arm in [0, 1]:
        curve = np.asarray(reference["arms"][arm]["primary"]["curve"])
        target = amplitude["arms"][arm]["primary"]["amplitude"]
        sig = cell_signature(curve_srsf(curve, t), t)
        errors.append(float(np.sqrt(distance_to_reference(sig, target, resolution)[0])))
    return dict(phase=phase, arm_discrepancies=errors, mean_discrepancy=float(np.mean(errors)))


def save(fig, stem, *, baseline=False):
    kwargs = dict(bbox_inches='tight')
    if not baseline:
        kwargs['pad_inches'] = .025
    fig.savefig(stem.with_suffix(".pdf"), **kwargs)
    fig.savefig(stem.with_suffix(".png"), dpi=180 if baseline else 220, **kwargs)
    plt.close(fig)
    print(stem.with_suffix(".pdf"))


def boxes(ax, frame, methods, colors, sizes, markers, replications, *, timing=False):
    """Same ordering, median symbols and replication checks for Figures 2 and 3."""
    width = .23 if timing else .78 / len(methods)
    points = dict(s=5, alpha=.25, zorder=2) if timing else dict(s=4, alpha=.23, rasterized=True)
    jitter = (.28 if timing else .29) * width
    if timing:
        frame = frame[frame.target == 'restricted amplitude-center distance']
    maximum = 0.
    for j, ((method, ridge, _), color) in enumerate(zip(methods, colors)):
        values = []
        selected = frame[(frame.method == method) & (frame.ridge_label == ridge)]
        for n in sizes:
            cell = selected[selected.n == n].sort_values('replication')
            if cell.replication.tolist() != list(range(replications)):
                raise ValueError(f'Expected {replications} distinct replications for {method}, n={n}.')
            if timing and not (cell.reference_value == 0).all():
                raise ValueError('Expected a zero amplitude contrast.')
            y = (cell.error if timing else cell.amplitude_reference_error).to_numpy()
            if not np.isfinite(y).all() or (not timing and (y <= 0).any()):
                raise ValueError('Invalid errors for this plotting scale.')
            values.append(y)
            maximum = max(maximum, y.max())
        pos = np.arange(len(sizes)) + (j - (len(methods)-1)/2)*width
        artists = ax.boxplot(values, positions=pos, widths=.82*width, patch_artist=True,
                             showfliers=False, manage_ticks=False)
        for box in artists['boxes']:
            box.set(**quotient_box_style(color))
        for kind in ('medians','caps','whiskers'):
            for line in artists[kind]:
                line.set(color=INK, linewidth=1.0 if timing else 1.1)
        rng = np.random.default_rng((450 if timing else 20261123) + j)
        for x, y in zip(pos, values):
            median_symbol(ax, x, y, color, markers[j])
            ax.scatter(x+rng.uniform(-jitter, jitter, len(y)), y, color=color, linewidths=0, **points)
    ax.set_xticks(np.arange(len(sizes)), sizes)
    return maximum


def stress_plot(results, project, sizes, cv_results):
    phase_references = []
    for scenario in ["broader_amplitude", "nonlinear_assignment"]:
        folder = results / scenario
        resolution = read(folder / "configuration.json")["settings"]["distance_resolution"]
        for phase in [0, 0.65]:
            phase_references.append(dict(scenario=scenario, **discrepancy(folder, phase, resolution)))
    (project / 'phase_centered_reference_discrepancies.json').write_text(json.dumps(phase_references, indent=2))
    config = read(results / "configuration.json")["settings"]
    frame = pd.read_csv(results / "stress_replications.csv", keep_default_na=False)
    frame = frame[frame.n.isin(sizes)]
    frame["amplitude_reference_error"] = pd.to_numeric(frame.amplitude_reference_error)
    cv = pd.read_csv(cv_results / "cv_center_replications.csv", keep_default_na=False)
    frame = pd.concat([frame, cv[cv.n.isin(sizes) & (cv.scenario != "timing_only")]], ignore_index=True)
    methods = [
        ("KRR quotient (CV)", "CV", "KRR quotient (CV)"),
        ("IPW quotient", "none", "IPW quotient"),
        ("Spline IPW quotient", "none", "Spline IPW quotient"),
        ("KRR unregistered SRSF (CV)", "CV", "KRR unregistered (CV)"),
        ("IPW unregistered SRSF", "none", "IPW unregistered"),
    ]
    methods.append(("Phase-centred IPW (curve)", "none", "Phase-centered IPW (curve)"))
    colors = [QUOTIENT_COLORS[i] for i in [0,2,3,4,5]] + ["#332288"]
    markers = [QUOTIENT_MARKERS[i] for i in [0,2,3,4,5]] + ["s"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2 + 0.8 * (len(sizes) - 2), 5.2), sharey=True)
    for i, phase in enumerate((0.0, 0.65)):
        for j, scenario in enumerate(("broader_amplitude", "nonlinear_assignment")):
            part = frame[(frame.scenario == scenario) & (frame.phase == phase)]
            boxes(axes[i, j], part, methods, colors, sizes, markers, config["replications"])
            title = "Broader peak-height mixture" if j == 0 else "Nonlinear treatment assignment"
            phase_text = "No phase variation" if phase == 0 else r"Phase variation ($\tau=0.65$)"
            axes[i, j].set_title(f"({chr(97 + 2 * i + j)}) {title}\n{phase_text}", loc="left")
            baseline = next(
                r["mean_discrepancy"]
                for r in phase_references
                if r["scenario"] == scenario and r["phase"] == phase
            )
            axes[i, j].axhline(baseline, color="#332288", ls="--", lw=1.1, zorder=1)
    # Use the same logarithmic range in all panels.
    plotted = frame.loc[
        np.logical_or.reduce(
            [(frame.method == method) & (frame.ridge_label == ridge) for method, ridge, _ in methods]
        ),
        "amplitude_reference_error",
    ]
    lower = min(plotted.min(), min(r["mean_discrepancy"] for r in phase_references))
    for ax in axes.flat:
        ax.set_xlim(-0.55, len(sizes) - 0.45)
        ax.set_yscale("log")
        ax.set_xlabel("Sample size $n$", labelpad=2)
        ax.grid(axis="y", alpha=0.17)
        ax.set_axisbelow(True)
        ax.set_ylim(lower * 0.75, plotted.max() * 1.25)
    for ax in axes[:, 0]:
        ax.set_ylabel("FR distance to\namplitude reference")
    handles = [quotient_key(c, markers[j]) for j, c in enumerate(colors)]
    labels = [m[2] for m in methods]
    handles.append(Line2D([], [], color="#332288", ls="--", lw=1.1))
    labels.append("Phase-centered population reference")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.54, .008), ncol=2,
               frameon=False, fontsize=8.3, columnspacing=1.7, handlelength=1.4, labelspacing=.4)
    fig.subplots_adjust(left=0.095, right=0.995, bottom=0.26, top=0.91, wspace=0.13, hspace=0.66)
    save(fig, project / 'figs' / 'two_peak_stress_with_phase_centered')


def timing_plot(results, project, sizes, cv_results):
    config = read(results / "configuration.json")
    if config["settings"]["scenario"] != "timing_only":
        raise ValueError("This figure requires the timing-only experiment.")
    amplitude = read(results / "amplitude_population_reference.json")
    if not np.array_equal(
        amplitude["arms"][0]["primary"]["amplitude"], amplitude["arms"][1]["primary"]["amplitude"]
    ):
        raise ValueError("The common amplitude-center selection must coincide.")
    common = read(results / "common_population_p0.65.json")
    phase = read(results / "phase_centered_population_p0.65.json")
    time = np.asarray(common["time"])
    if not np.array_equal(time, phase["time"]):
        raise ValueError("Population reference grids differ.")
    common_delta = np.diff(np.asarray(common["means"]), axis=0)[0]
    phase_delta = np.asarray(phase["arms"][1]["primary"]["curve"]) - np.asarray(
        phase["arms"][0]["primary"]["curve"]
    )
    frame = pd.read_csv(results / 'target_contrast_replications.csv')
    frame = frame[frame.phase == 0.65]
    replications = config["settings"]["replications"]
    cv = pd.read_csv(cv_results / "cv_contrast_replications.csv")
    frame = pd.concat([frame, cv[(cv.scenario == "timing_only") & (cv.phase == 0.65)]], ignore_index=True)
    methods = [
        ("KRR quotient (CV)", "CV", "KRR quotient (CV)"),
        ("IPW quotient", "not applicable", "IPW quotient"),
    ]
    colors = [QUOTIENT_COLORS[i] for i in [0, 2]]
    markers = [QUOTIENT_MARKERS[i] for i in [0, 2]]
    plt.rcParams["axes.titlesize"] = 10
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1.04, 1.]})
    left.plot(time, common_delta, color=INK, lw=1.7, label="Common-time mean")
    left.plot(time, phase_delta, color=INK, lw=1.7, ls="--", label="Phase-centered mean")
    left.axhline(0.0, color=".65", lw=0.7, zorder=0)
    left.set(
        title="(a) Curve targets retain timing",
        xlabel="Time $t$",
        ylabel="Treated minus control",
        xlim=(0.0, 1.0),
        ylim=(-1.12, 1.12),
    )
    if config["settings"]["quick"]:
        left.autoscale(enable=True, axis="y")
    left.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    left.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    legend = dict(loc="upper center", bbox_to_anchor=(.5,-.27), frameon=False,
                  borderaxespad=0., labelspacing=.35)
    left.legend(**legend, fontsize=8.4, handlelength=2.1)
    maximum_error = boxes(right, frame, methods, colors, sizes, markers, replications, timing=True)
    right.set(
        title="(b) Amplitude target removes timing",
        xlabel="Sample size $n$",
        ylabel="Absolute error (FR distance)",
        ylim=(-0.001, max(0.075, 1.06 * maximum_error)),
    )
    right.set_yticks([0.0, 0.02, 0.04, 0.06])
    right.text(.97, .96, "Population contrast = 0", ha="right", va="top",
               transform=right.transAxes, fontsize=8.4)
    handles = [quotient_key(c, m) for c, m in zip(colors, markers)]
    right.legend(handles, [m[2] for m in methods], **legend, fontsize=8., handlelength=1.2)
    for ax in (left, right):
        ax.grid(axis="y", alpha=0.16)
        ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.085, right=0.992, bottom=0.36, top=0.89, wspace=0.32)
    save(fig, project / 'figs' / 'two_peak_timing_only_compact')


def phase_contrast_table(stress, output, sizes, reps):
    """Table S4 compares fitted curves with their own phase-centered contrast."""
    summary = pd.read_csv(stress / "stress_contrast_summary.csv")
    rows = []
    for scenario, propensity in [
        ("broader_amplitude", "logistic"),
        ("nonlinear_assignment", "logistic"),
        ("nonlinear_assignment", "spline"),
    ]:
        method = (
            "Phase-centred IPW (curve)"
            if propensity == "logistic"
            else "Phase-centred spline IPW (curve)"
        )
        subset = summary[
            (summary.phase == 0.65)
            & (summary.scenario == scenario)
            & (summary.method == method)
            & (summary.target == "phase-centered effect curve")
        ].set_index("n")
        row = {"scenario": scenario, "propensity": propensity}
        for n in sizes:
            if subset.at[n, "error_count"] != reps:
                raise ValueError(f"Incomplete phase-centered results for {scenario}, {propensity}, n={n}")
            row[f"n={n}"] = f"{subset.at[n, 'error_mean']:.4f} ({subset.at[n, 'error_mcse']:.4f})"
        rows.append(row)
    pd.DataFrame(rows).to_csv(output / "table_s4_phase_centered.csv", index=False)


def plot_figures(results, source=None):
    """Use only the saved fits, CSVs and numerical population references."""
    stress, timing, cv = source or (results / p for p in ("stress", "timing", "cv"))
    cfg = read(cv / "configuration.json")
    for folder in (stress, timing, cv):
        status = read(folder / 'completion.json')
        settings = cfg if folder == cv else read(folder / 'configuration.json')['settings']
        if any(settings[k] != cfg[k] for k in ("sample_sizes", "phase_strengths", "replications")):
            raise ValueError(f"CV and baseline settings differ in {folder}")
        expected = (len(settings.get('scenarios', [None])) * len(cfg['sample_sizes'])
                    * len(cfg['phase_strengths']) * cfg['replications'])
        if (status['status'] != 'complete' or status.get('failed_cases', 0)
                or status['completed_cases'] != expected):
            raise ValueError(f'Incomplete run in {folder}')
    plt.rcParams.update({"font.size":9, "font.family":"DejaVu Sans", "axes.labelsize":9,
        "axes.titlesize":9.4, "axes.spines.top":False, "axes.spines.right":False,
        "pdf.fonttype":42, "axes.linewidth":.8})
    (results / "figs").mkdir(parents=True, exist_ok=True)
    sizes = cfg["sample_sizes"]
    main_sizes = [100, 250] if set(sizes) >= {100, 250} else sizes
    stress_plot(stress, results, main_sizes, cv)
    timing_plot(timing, results, main_sizes, cv)
    phase_contrast_table(stress, results, main_sizes, cfg["replications"])


COLORS = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#777777']


def baseline_boxes(ax, frame, sizes, methods, metric, colors=COLORS):
    width = .76/len(methods)
    for j, method in enumerate(methods):
        values = [frame[(frame.method == method) & (frame.n == n)][metric].dropna().to_numpy()
                  for n in sizes]
        if any(len(v) == 0 for v in values):
            raise ValueError(f'Missing values for {method}: {metric}')
        pos = np.arange(len(sizes))+(j-(len(methods)-1)/2)*width
        artists = ax.boxplot(values, positions=pos, widths=.85*width, patch_artist=True,
            showfliers=False, manage_ticks=False, medianprops={'linewidth':1.5})
        for box in artists['boxes']:
            box.set(facecolor=colors[j], edgecolor=colors[j], alpha=.3)
        for part in ['medians', 'whiskers', 'caps']:
            for line in artists[part]:
                line.set(color=colors[j])
        rng = np.random.default_rng(410+j)
        for position, value in zip(pos, values):
            ax.scatter(position+rng.uniform(-.28*width, .28*width, len(value)), value,
                s=5, alpha=.2, color=colors[j], rasterized=True)
    ax.set_xticks(np.arange(len(sizes)), sizes)
    ax.grid(axis='y', alpha=.18)
    ax.set_axisbelow(True)


def plot_baseline(output):
    """Figure S7. Two fixed ridges with common-time and amplitude targets."""
    frame = pd.read_csv(output/'replication_results.csv')
    phases, sizes = sorted(frame.phase.unique()), sorted(frame.n.unique())
    ridges = sorted(frame.loc[frame.method=='KRR quotient', 'ridge_label'].unique(), key=float, reverse=True)
    plt.rcParams.update({'font.size':10.5, 'axes.titlesize':11, 'axes.labelsize':11,
        'axes.spines.top':False, 'axes.spines.right':False, 'pdf.fonttype':42})
    # Collapse only exactly coincident outputs, after checking the two arm-error series.
    left = frame[frame.method=='KRR-ID'].set_index(['n','replication','phase'])
    right = frame[frame.method=='KRR-AD'].set_index(['n','replication','phase'])
    if not left.index.equals(right.index):
        raise ValueError('Missing paired common-time results.')
    if np.array_equal(left.common_time_arm_error.to_numpy(), right.common_time_arm_error.to_numpy()):
        common = frame[frame.method!='KRR-AD'].copy()
        common.loc[common.method=='KRR-ID', 'method'] = 'KRR-ID / KRR-AD'
        common_methods = ['KRR-ID / KRR-AD', 'Pointwise DR', 'Hilbert DR-GATE', 'IPW (HT)']
        legend_colors = [COLORS[0], COLORS[3], COLORS[1], COLORS[4]]
    else:
        common = frame
        common_methods = ['KRR-ID', 'KRR-AD', 'Pointwise DR', 'Hilbert DR-GATE', 'IPW (HT)']
        legend_colors = [COLORS[0], COLORS[2], COLORS[3], COLORS[1], COLORS[4]]
    # Both lower-panel outputs are assessed in the same quotient metric.
    # The full phase-centered curve does not target the quotient center, so
    # show its numerical population discrepancy as well as its sample fits.
    amplitude = frame[frame.method.isin(['KRR quotient', 'Phase-centred IPW (curve)'])].copy()
    amplitude_methods = []
    for ridge in ridges:
        label = f'KRR quotient ({float(ridge):g})'
        amplitude.loc[(amplitude.method=='KRR quotient') & (amplitude.ridge_label==ridge),
            'method'] = label
        amplitude_methods.append(label)
    amplitude_methods.append('Phase-centred IPW (curve)')
    amplitude_colors = [COLORS[0], COLORS[1], COLORS[2]]
    if len(ridges) != 2:
        raise ValueError('The compact comparison expects both prespecified KRR ridges.')
    target_discrepancies = {p:discrepancy(output,p)['mean_discrepancy'] for p in phases}
    fig, axes = plt.subplots(2,len(phases),figsize=(8.5,5.7),sharex=True,sharey='row',squeeze=False)
    for j, phase in enumerate(phases):
        phase_label = 'No phase variation' if phase==0 else fr'Phase variation ($\tau={phase:g}$)'
        baseline_boxes(axes[0,j], common[common.phase==phase], sizes, common_methods,
            'common_time_arm_error', colors=legend_colors)
        baseline_boxes(axes[1,j], amplitude[amplitude.phase==phase], sizes, amplitude_methods,
            'amplitude_reference_error', colors=amplitude_colors)
        axes[1,j].axhline(target_discrepancies[phase], color=COLORS[2],
            linestyle='--', linewidth=1.3, alpha=.9, zorder=2)
        axes[0,j].set_title(f'{chr(65+j)}  {phase_label}', loc='left')
        axes[1,j].set_title(f'{chr(67+j)}  Amplitude comparison', loc='left')
        axes[1,j].set_xlabel('Sample size $n$')
    common_values = common[common.method.isin(common_methods)].common_time_arm_error.dropna()
    amplitude_values = amplitude.amplitude_reference_error.dropna()
    for ax in axes[0]:
        ax.set_ylim(0, common_values.max()*1.07)
    for ax in axes[1]:
        ax.set_yscale('log')
        ax.set_ylim(min(amplitude_values.min(), min(target_discrepancies.values()))*.75,
                    max(amplitude_values.max(), max(target_discrepancies.values()))*1.25)
    axes[0,0].set_ylabel('Common-time mean\n$L_2$ error')
    axes[1,0].set_ylabel('FR distance to\namplitude reference')
    fig.legend([Patch(facecolor=c, edgecolor=c, alpha=.5) for c in legend_colors],
        common_methods, loc='center', bbox_to_anchor=(.55,.575),
        ncol=len(common_methods),frameon=False,fontsize=9.5,columnspacing=1.2)
    handles = [Patch(facecolor=c, edgecolor=c, alpha=.5) for c in amplitude_colors]
    handles.append(Line2D([0],[0],color=COLORS[2],linestyle='--',linewidth=1.3))
    labels = [fr'KRR quotient ($\lambda={float(ridge):g}$)' for ridge in ridges]
    labels += ['Phase-centered IPW (curve)', 'Phase-centered population reference']
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.55,.005),
        ncol=2,frameon=False,fontsize=9.5,columnspacing=1.8)
    fig.subplots_adjust(left=.11,right=.99,top=.94,bottom=.19,wspace=.12,hspace=.52)
    save(fig, output/'two_peak_separate_curve_targets', baseline=True)
