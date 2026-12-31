"""Build the Parkinson@Home main and supplementary panels from saved model fits."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from . import run_parkinsons as study


GROUP_ONE = "#2269A5"
GROUP_ZERO = "#CB7438"
CONTRAST = "#55388C"
IPW = "#138778"

# Keys link each layout to the corresponding cohort rather than to list position.
LABELS = {
    "gait_pd_control": ("Gait", "Gait energy: PD ({}) / controls ({})"),
    "tremor_annotated": ("Annotated tremor", "Tremor: annotated ({}) / remaining ({})"),
    "tremor_pd_control": ("Pooled PD tremor", "Tremor: PD ({}) / controls ({})"),
}


def _save(fig, destination: Path, *, dpi=180, padding=0.08):
    fig.savefig(destination, bbox_inches="tight", pad_inches=padding)
    fig.savefig(destination.with_suffix(".png"), dpi=dpi, bbox_inches="tight", pad_inches=padding)
    plt.close(fig)


def _check_saved_cohort(data, participants):
    if (
        not np.array_equal(data["participant_ids"], participants["participant_id"])
        or not np.array_equal(data["treatment"], participants["treatment"])
        or not np.allclose(data["outcomes"].mean(axis=1), participants["daily_outcome"], rtol=1e-10, atol=1e-12)
    ):
        raise ValueError("Saved participants, groups or daily averages differ from the current inputs.")


def _load_panel(directory, comparison, summary):
    """Check fitted values against the cohort before calculating IPW references."""
    name = comparison.name
    if not all(
        summary[key]
        for key in (
            "krr_fr_control_converged",
            "krr_fr_treated_converged",
            "krr_fr_between_center_alignment_converged",
        )
    ):
        raise ValueError(f"Inspect convergence diagnostics before plotting {name}.")
    data = study._load_comparison(comparison)
    _check_saved_cohort(data, pd.read_csv(directory / f"{name}_participants.csv"))
    frame = pd.read_csv(directory / f"{name}_curves.csv")
    outcomes = data["outcomes"]
    if len(frame) != outcomes.shape[1] or not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"Invalid curve values or grid in {name}.")
    if (frame["krr_ad_jackknife_se"] < 0).any():
        raise ValueError(f"Invalid jackknife standard errors in {name}.")
    np.testing.assert_allclose(frame.krr_ad_mu1 - frame.krr_ad_mu0, frame.krr_ad_effect, atol=1e-12)
    np.testing.assert_allclose(
        np.sqrt(np.trapezoid(frame.krr_ad_effect**2, study.OUTPUT_GRID)),
        summary["krr_ad_l2_contrast"],
        atol=1e-12,
    )
    values_one, weights_one, values_zero, weights_zero, _ = study._ipw_daily_distribution(
        data["treatment"], data["covariates"], outcomes
    )
    one = data["treatment"] == 1
    ipw = weights_one @ outcomes[one] - weights_zero @ outcomes[~one]
    np.testing.assert_allclose(
        ipw.mean(), weights_one @ values_one - weights_zero @ values_zero, atol=1e-12
    )
    return dict(
        name=name,
        frame=frame,
        ipw=ipw,
        daily_one=values_one,
        daily_zero=values_zero,
        weights_one=weights_one,
        weights_zero=weights_zero,
    )


def _time_axis(axis, labels):
    # Manuscript plotting convention. The 91 exports carry no absolute timestamps.
    axis.set_xlim(0, 24)
    axis.set_xticks([0, 8, 16, 24])
    axis.set_xticklabels(["00:00", "08:00", "16:00", "24:00"] if labels else [])
    if labels:
        axis.set_xlabel("Time of day")


def _decorate_common(axis: plt.Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#D8DDE3", linewidth=0.6, alpha=0.75)
    axis.set_axisbelow(True)
    axis.tick_params(length=3)


def _common_figure(datasets, destination):
    fig, axes = plt.subplots(
        3, 3, figsize=(7.2, 6.0), gridspec_kw={"width_ratios": [1.0, 1.20, 1.20]}
    )
    fig.subplots_adjust(left=0.075, right=0.986, bottom=0.075, top=0.835, hspace=0.72, wspace=0.43)
    fig.legend(
        handles=[
            Line2D([], [], color=GROUP_ONE, lw=2, label=r"Group $X=1$"),
            Line2D([], [], color=GROUP_ZERO, lw=2, label=r"Group $X=0$"),
            Line2D([], [], color=CONTRAST, lw=2, label="KRR-AD contrast"),
            Line2D([], [], color=IPW, lw=1.5, ls="--", label="IPW reference"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.53, 1.005),
        ncol=4,
        frameon=False,
        fontsize=8.4,
        columnspacing=1.1,
        handlelength=1.6,
    )
    hours = np.linspace(0, 24, len(study.OUTPUT_GRID))
    for row, item in enumerate(datasets):
        title = (
            chr(65 + row)
            + "  "
            + LABELS[item["name"]][1].format(len(item["daily_one"]), len(item["daily_zero"]))
        )
        density, means, contrast = axes[row]
        frame = item["frame"]
        values_one, weights_one = item["daily_one"], item["weights_one"]
        values_zero, weights_zero = item["daily_zero"], item["weights_zero"]
        lower, upper = min(values_one.min(), values_zero.min()), max(
            values_one.max(), values_zero.max()
        )
        padding = 0.08 * max(upper - lower, 1e-6)
        evaluation = np.linspace(lower - padding, upper + padding, 600)
        for values, weights, color, rug in [
            (values_one, weights_one, GROUP_ONE, 0.025),
            (values_zero, weights_zero, GROUP_ZERO, 0.075),
        ]:
            estimate = gaussian_kde(values, weights=weights)(evaluation)
            density.plot(evaluation, estimate, color=color, lw=1.5)
            density.fill_between(evaluation, 0, estimate, color=color, alpha=0.06)
            density.axvline(weights @ values, color=color, ls="--", lw=1)
            density.plot(
                values,
                np.full(values.shape, rug),
                "|",
                color=color,
                markersize=4,
                transform=density.get_xaxis_transform(),
            )
        density.set(xlim=(evaluation[0], evaluation[-1]), ylim=(0, None), ylabel="Density")
        density.xaxis.set_major_locator(plt.MaxNLocator(3))
        if row == 2:
            density.set_xlabel("Daily average")
        means.plot(hours, frame["krr_ad_mu1"], color=GROUP_ONE, lw=1.6)
        means.plot(hours, frame["krr_ad_mu0"], color=GROUP_ZERO, lw=1.6)
        means.set_ylabel("Energy" if row == 0 else "Probability")
        effect, se = frame["krr_ad_effect"].to_numpy(), frame["krr_ad_jackknife_se"].to_numpy()
        contrast.axhline(0, color=".5", lw=0.65)
        contrast.fill_between(
            hours, effect - se, effect + se, color=CONTRAST, alpha=0.16, linewidth=0
        )
        contrast.plot(hours, effect, color=CONTRAST, lw=1.65)
        contrast.plot(hours, item["ipw"], color=IPW, lw=1.25, ls="--")
        contrast.set_ylabel("Difference")
        for ax in (means, contrast):
            _time_axis(ax, labels=(row == 2))
        for ax in axes[row]:
            _decorate_common(ax)
            ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        pos = density.get_position()
        fig.text(
            pos.x0,
            pos.y1 + (0.065 if row == 0 else 0.022),
            title,
            fontsize=10,
            fontweight="medium",
            ha="left",
            va="bottom",
        )
    for ax, title in zip(
        axes[0], ["Weighted daily averages", "KRR-AD mean profiles", "Adjusted contrasts"]
    ):
        ax.set_title(title, fontsize=9.1, pad=7)
    _save(fig, destination)


def _decorate_amplitude(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e3e6e8", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=0.7)


def _amplitude_figure(datasets, destination):
    zero, one = GROUP_ZERO, GROUP_ONE
    fig, axes = plt.subplots(1, 3, figsize=(6.0, 2.10))
    fig.subplots_adjust(left=0.105, right=0.995, bottom=0.22, top=0.74, wspace=0.34)
    for index, (ax, item) in enumerate(zip(axes, datasets)):
        data = item["frame"]
        title = f"({chr(97+index)}) {LABELS[item['name']][0]}"
        u = study.OUTPUT_GRID
        ax.plot(u, data.krr_fr_control_centered, color=zero, linewidth=1.5)
        ax.plot(
            u,
            data.krr_fr_treated_centered_raw,
            color=one,
            linewidth=1.0,
            linestyle="--",
            alpha=0.60,
        )
        ax.plot(u, data.krr_fr_treated_centered_aligned, color=one, linewidth=1.5)
        ax.axhline(0, color=".6", linewidth=0.5)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_title(title, loc="left", pad=5)
        _decorate_amplitude(ax)
    fig.supxlabel(r"Reference coordinate $u$", fontsize=8.2, y=0.025)
    fig.supylabel("Change from initial value", fontsize=8.2, x=0.008)
    fig.legend(
        handles=[
            Line2D([], [], color=zero, linewidth=1.5, label=r"Group $0$"),
            Line2D([], [], color=one, linewidth=1.5, label=r"Group $1$: aligned"),
            Line2D(
                [],
                [],
                color=one,
                linewidth=1.0,
                linestyle="--",
                alpha=0.6,
                label=r"Group $1$: before alignment",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.54, 1.015),
        ncol=3,
        frameon=False,
        columnspacing=1.2,
        handlelength=1.8,
    )
    _save(fig, destination, dpi=220, padding=0.025)


def build_figures(directory):
    """Plot saved contrasts using the original grid and manuscript layout."""
    directory = Path(directory)
    summaries = json.loads((directory / "parkinsons_summary.json").read_text())
    rows = {row["comparison"]: row for row in summaries}
    panels = [_load_panel(directory, c, rows[c.name]) for c in study.COMPARISONS]
    ipw_references = {
        item["name"]: {
            "group_one_weighted_daily_mean": float(item["weights_one"] @ item["daily_one"]),
            "group_zero_weighted_daily_mean": float(item["weights_zero"] @ item["daily_zero"]),
            "ipw_contrast_profile": item["ipw"].tolist(),
        }
        for item in panels
    }
    (directory / "parkinsons_ipw_references.json").write_text(
        json.dumps(ipw_references, indent=2) + "\n", encoding="utf-8"
    )
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.labelsize": 8.2,
            "axes.titlesize": 8.6,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    ):
        _amplitude_figure(panels, directory / "parkinsons_fisher_rao_main.pdf")
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.labelsize": 8.7,
            "axes.titlesize": 9.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 9.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.titleweight": "medium",
        }
    ):
        _common_figure(panels, directory / "parkinsons_common_time_summary.pdf")
