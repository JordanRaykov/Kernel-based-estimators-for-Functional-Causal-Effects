"""Common-time and radial comparisons (Figures 1, 4, S1, S2, S5 and S6)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from .synthetic_style import BLUE, ORANGE, GREEN, PURPLE, GRAY, INK, box_style, key


BINARY = [
    ("Gretton-scalar-KRR", "KRR-ID"),
    ("Proposed-adaptive-output-KRR", "KRR-AD"),
    ("Pointwise-IPW", "IPW"),
    ("Pointwise-DR", "AIPW"),
    ("Kurisu-DR-GATE", "DR-GATE"),
]
CONTINUOUS = [
    ("KRR-treatment-only", "KRR-T"),
    ("KRR-adjusted-identity", "KRR-ID"),
    ("KRR-adjusted-adaptive", "KRR-AD"),
    ("DR-Kennedy-CF", "Kennedy et al. (2017)"),
    ("DR-Bhattacharjee-CF", "CTROCIN"),
]
PALETTE = ["#1764a3", "#d66b16", "#7b7b7b", "#9364a8", "#00866c"]
PHASE_METHODS = [
    ("KRR-unregistered", "KRR-U", PALETTE[0], "o"),
    ("KRR-intrinsic-FR", "KRR-FR", PALETTE[1], "s"),
    ("KRR-oracle-aligned", "KRR-OR (oracle)", PALETTE[2], "^"),
    ("Kurisu-DR-GATE-global-FR", "Global DR-GATE", PALETTE[4], "D"),
    ("Kurisu-DR-GATE-local-FR", "Local DR-GATE", PALETTE[3], "v"),
]


def fonts(size, title, tick, legend):
    return {
        **matplotlib.rcParamsDefault, "backend": "Agg", "font.family": "DejaVu Sans",
        "font.size": size, "axes.labelsize": size, "axes.titlesize": title,
        "xtick.labelsize": tick, "ytick.labelsize": tick, "legend.fontsize": legend,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    }


SUPPLEMENT = fonts(9, 9.4, 8.4, 8.3)


def check_pairing(data):
    if not data.groupby(["n", "replication"]).seed.nunique().eq(1).all():
        raise ValueError("Methods and noise regimes must share each replication's seed.")


def summarize(frame, methods, reps):
    """Summarize the plotted errors, paired gains and output choices."""
    check_pairing(frame)
    labels = dict(methods)
    keys = ["regime", "n", "metric", "replication"]
    errors = frame.pivot(index=keys, columns="method", values="value").rename(columns=labels)
    if set(errors.columns) != set(labels.values()) or not np.isfinite(errors).all().all():
        raise ValueError("Every replication must include all five methods.")
    if (errors <= 0).any().any():
        raise ValueError("Errors must be positive on a log scale.")
    groups = keys[:-1]
    if not errors.groupby(level=groups).size().eq(reps).all() or set(frame.replication) != set(range(reps)):
        raise ValueError("Missing or unexpected replication.")
    summary = errors.groupby(level=groups).mean()[list(labels.values())]
    gain = errors["KRR-AD"] - errors["KRR-ID"]
    summary["AD_minus_ID_mean"] = gain.groupby(level=groups).mean()
    summary["AD_minus_ID_mcse"] = gain.groupby(level=groups).sem()
    summary["AD_lower_count"] = gain.lt(0).groupby(level=groups).sum()
    adaptive = frame[frame.method.map(labels).eq("KRR-AD")].set_index(keys)
    if adaptive.output_operator.isna().any():
        raise ValueError("Missing adaptive output choices.")
    summary["AD_smoothed_count"] = adaptive.output_operator.ne("identity").groupby(level=groups).sum()
    return summary


def jitter_stream(previous_points=0):
    # Match the original order of panels and replicate jitter.
    rng = np.random.default_rng(42)
    rng.bit_generator.advance(previous_points)
    return rng


def style(ax, compact=False):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e3e6e8", lw=0.5 if compact else 0.55)
    ax.set_axisbelow(True)
    if compact:
        ax.tick_params(length=2.5, width=0.7)
    else:
        ax.tick_params(length=3)


def save(fig, name, destination, pad=0.045, dpi=200):
    destination.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(destination / f"{name}.{ext}", dpi=dpi, bbox_inches="tight", pad_inches=pad)
    plt.close(fig)


def box(rng, ax, values, position, color, width=0.12, *, hatch=None, continuous=False):
    compact = hatch is not None
    line = INK if compact else color
    props = box_style(color, hatch) if compact else dict(
        facecolor=color + "35", edgecolor=color, linewidth=0.8
    )
    end = dict(color=line, linewidth=0.65 if compact else 0.7)
    ax.boxplot(
        [values], positions=[position], widths=width, whis=1.5,
        showfliers=False, patch_artist=True, manage_ticks=False, boxprops=props,
        medianprops=dict(color=line, linewidth=1.1 if compact else 1.3),
        whiskerprops=end, capprops=end,
    )
    size, opacity, spread = (3.3, 0.28, 0.04) if continuous else (3.2, 0.27, width * 0.35)
    if compact:
        size, opacity, spread = 2.4, 0.25, 0.042
    ax.scatter(
        position + rng.uniform(-spread, spread, len(values)), values, s=size,
        color=color, alpha=opacity, edgecolors="none", zorder=2,
    )


def panels(data, methods, sizes, regimes, metrics, colors, *, kind):
    """Plot mean-curve, effect-curve or surface errors by sample size."""
    compact, continuous = kind == "main", kind == "continuous"
    if compact:
        figsize, left, bottom, top, spacing = (6, 2.35), 0.105, 0.30, 0.88, 0.17
        legend, columns, length = (0.54, 0.005), 1.1, 1.45
    elif continuous:
        figsize, left, bottom, top, spacing = (7.1, 2.7), 0.10, 0.31, 0.90, 0.15
        legend, columns, length = (0.54, -0.008), 1.1, 1.1
    else:
        figsize, left, bottom, top, spacing = (7.1, 4.15), 0.085, 0.17, 0.93, 0.18
        legend, columns, length = (0.53, -0.005), 1.2, 1.5
    rng = jitter_stream()
    fig, axes = plt.subplots(len(metrics), 2, figsize=figsize, sharey="row", squeeze=False)
    fig.subplots_adjust(left=left, right=0.995, bottom=bottom, top=top, wspace=spacing, hspace=0.15)
    hatches = ["", "///", "..", "\\\\", "xx"] if compact else [None] * 5
    offset = 0.15 if continuous else 0.145
    grouped = data.groupby(["regime", "method", "metric", "n"])
    for col, (regime, title) in enumerate(regimes):
        for row, (metric, ylabel) in enumerate(metrics):
            ax = axes[row, col]
            for j, (method, _) in enumerate(methods):
                for k, n in enumerate(sizes):
                    group = grouped.get_group((regime, method, metric, n))
                    values = group.sort_values("replication").value.to_numpy()
                    box(rng, ax, values, k + (j - 2) * offset, colors[j],
                        hatch=hatches[j], continuous=continuous)
            ax.set_yscale("log")
            ax.set_xlim(-0.5, len(sizes) - 0.5)
            ax.set_xticks(range(len(sizes)), sizes)
            if row == len(metrics) - 1:
                ax.set_xlabel("Sample size $n$", labelpad=3 if compact else 4)
            else:
                ax.tick_params(labelbottom=False)
            if not col:
                ax.set_ylabel(ylabel)
            if not row:
                ax.set_title(title, loc="left", pad=5 if compact else 6)
            style(ax, compact)
    handles = []
    for (_, label), c, hatch in zip(methods, colors, hatches):
        if compact:
            handles.append(key(c, hatch, label))
        else:
            label = label.replace(" (2017)", "\n(2017)").replace("AIPW", "DR")
            handles.append(Patch(facecolor=c + ("35" if continuous else "55"), edgecolor=c, label=label))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=legend, ncol=5,
               frameon=False, columnspacing=columns, handlelength=length)
    return fig


def binary_figures(data, output, reps):
    rough, smooth = "hilbert_rough_measurement", "hilbert_smooth_matched_energy"
    metrics = [("endpoint_error", "Mean-trajectory error"), ("effect_curve_l2_error", "Effect-curve error")]
    selected = data[data.metric.isin(dict(metrics)) & data.method.isin(dict(BINARY))
                    & data.regime.isin([rough, smooth])]
    summarize(selected, BINARY, reps).to_csv(output / "summary.csv")
    with plt.rc_context(fonts(8.2, 8.6, 7.8, 7.8)):
        fig = panels(selected, BINARY, [100, 250],
                     [(rough, "(a) Rough noise"), (smooth, "(b) Smooth noise, matched energy")],
                     [("effect_curve_l2_error", r"Effect-curve $L_2$ error")],
                     [BLUE, ORANGE, GRAY, PURPLE, GREEN], kind="main")
        save(fig, "binary_effect_error_main", output / "figs", 0.025, 220)
    with plt.rc_context(SUPPLEMENT):
        fig = panels(selected, BINARY, [50, 100, 250, 500],
                     [(rough, "A  Rough noise"), (smooth, "B  Smooth, matched energy")],
                     metrics, PALETTE, kind="supplement")
        save(fig, "binary_common_compact", output / "figs")


@plt.rc_context(fonts(9.5, 10, 9, 9))
def continuous_figure(data, output, reps):
    ise = data[data.method.isin(dict(CONTINUOUS)) & data.metric.eq("integrated_surface_error")]
    summarize(ise, CONTINUOUS, reps).to_csv(output / "summary.csv")
    fig = panels(ise, CONTINUOUS, [50, 100, 250],
                 [("nonlinear_dose_smooth_process", "A  Smooth noise"),
                  ("nonlinear_dose_rough_measurement", "B  Rough noise")],
                 [("integrated_surface_error", "Integrated squared\nsurface error")],
                 ["#777777", *PALETTE[:2], *PALETTE[3:]], kind="continuous")
    save(fig, "continuous_common_time_compact", output / "figs", 0.04, 220)


def check_values(group, reps):
    values = group.value.to_numpy()
    if (
        len(values) != reps
        or set(group.replication) != set(range(reps))
        or not np.isfinite(values).all()
        or (values <= 0).any()
    ):
        raise ValueError("Log-scale panels require complete positive errors in each group.")
    return values


@plt.rc_context(SUPPLEMENT)
def calibration_figure(cal, destination, quick):
    check_pairing(cal)
    rng = jitter_stream(24610)
    sizes = [100] if quick else [100, 300, 1000]
    reps = 2 if quick else 50
    cal_methods = [("KRR-risk-radial", "KRR-risk (radial)", PALETTE[1], "s"), *PHASE_METHODS[3:]]
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.15), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.11, right=0.995, bottom=0.17, top=0.93, wspace=0.14, hspace=0.16)
    for row, prop in enumerate(["correct", "misspecified"]):
        for col, nuis in enumerate(["affine", "nonlinear"]):
            ax = axes[row, col]
            for j, (method, label, c, m) in enumerate(cal_methods):
                for pos, n in enumerate(sizes):
                    fit_prop = "not_applicable" if method == "KRR-risk-radial" else prop
                    vals = cal.loc[
                        cal.nuisance_regime.eq(nuis)
                        & cal.method.eq(method)
                        & cal.propensity_regime.eq(fit_prop)
                        & cal.n.eq(n)
                        & cal.metric.eq("radial_endpoint_scale_error")
                    ]
                    vals = check_values(vals, reps)
                    box(rng, ax, vals, pos + (j - 1) * 0.22, c, width=0.18)
            ax.set_xticks(range(len(sizes)), sizes)
            if row == 1:
                ax.set_xlabel("Sample size " + r"$n$")
            if row == 0:
                ax.set_title(chr(65 + col) + "  " + nuis.capitalize() + " nuisance", loc="left")
            if col == 0:
                label = "All-covariate propensity" if row == 0 else r"Propensity omits $V_2$"
                ax.set_ylabel(label + "\nEndpoint-scale error", fontsize=8.5)
            ax.set_yscale("log")
            ax.set_xlim(-0.5, len(sizes) - 0.5)
            style(ax)
    fig.legend(
        handles=[
            Patch(facecolor=c + "35", edgecolor=c, label=label) for _, label, c, _ in cal_methods
        ],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.54, -0.005),
        frameon=False,
        columnspacing=1.4,
        handlelength=1.6,
    )
    save(fig, "binary_regression_compact", destination)


@plt.rc_context(SUPPLEMENT)
def registration_figure(stress, destination, quick):
    check_pairing(stress)
    rng = jitter_stream(24210)
    reps = 1 if quick else 10
    if (
        not stress.target_status.eq("exact_quotient_endpoints_and_contrast").all()
        or not stress.n.eq(40 if quick else 300).all()
        or not stress.nuisance_regime.eq("nonlinear").all()
        or set(stress.propensity_regime.dropna()) != {"correct", "not_applicable"}
    ):
        raise ValueError("Unexpected radial registration setup.")

    strengths = [0.0, 0.35, 0.65, 0.95]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.85))
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.32, top=0.88, wspace=0.28)
    for ax, metric, title, ylabel in zip(
        axes,
        ["endpoint_error", "contrast_error"],
        ["A  Amplitude centers", "B  Amplitude contrast"],
        ["Quotient endpoint error", "Quotient contrast error"],
    ):
        for j, (method, label, c, m) in enumerate(PHASE_METHODS):
            positions = np.arange(4) + (j - 2) * 0.105
            subset = stress[stress.method.eq(method) & stress.metric.eq(metric)]
            means = []
            for pos, level in zip(positions, strengths):
                values = check_values(subset[subset.phase_strength.eq(level)], reps)
                ax.scatter(pos + rng.uniform(-0.017, 0.017, len(values)), values,
                           s=11, marker=m, color=c, alpha=0.5, edgecolors="none", zorder=3)
                means.append(values.mean())
            ax.plot(positions, means, color=c, marker=m, ms=5, mfc="white", mew=1.2, lw=1.1, zorder=4)
        ax.set_xticks(range(4), ["0", ".35", ".65", ".95"])
        ax.set_xlabel("Phase strength")
        ax.set_ylabel(ylabel)
        ax.set_yscale("log")
        ax.set_title(title, loc="left")
        style(ax)
    handles = [
        Line2D([], [], color=c, marker=m, lw=1.2, label=label) for _, label, c, m in PHASE_METHODS
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.53, -0.015),
        frameon=False,
        columnspacing=1.5,
        handlelength=1.8,
    )
    save(fig, "binary_phase_compact", destination)
