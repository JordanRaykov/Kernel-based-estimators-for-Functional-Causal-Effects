"""Stable method colors with redundant monochrome box patterns."""

from matplotlib.colors import to_rgba
from matplotlib.patches import Patch

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
GRAY = "#666666"
INK = "#222222"


def box_style(color, hatch=""):
    # Keep outlines and hatches opaque; transparency applies only to the fill.
    return dict(facecolor=to_rgba(color, 0.17), edgecolor=INK, hatch=hatch, linewidth=0.8)


def key(color, hatch="", label=None):
    return Patch(**box_style(color, hatch), label=label)


# Quotient comparisons use distinct colors AND median symbols; fine hatching
# alone is too small to identify these variants at manuscript scale.
QUOTIENT_COLORS = ["#0072B2", "#D55E00", "#666666", "#CC79A7", "#56B4E9", "#009E73"]
QUOTIENT_MARKERS = ["o", "s", "^", "D", "v", "P"]


def quotient_box_style(color):
    return dict(facecolor=to_rgba(color, 0.40), edgecolor=color, linewidth=1.1)


def median_symbol(ax, x, values, color, marker):
    import numpy as np

    ax.plot(
        x,
        np.median(values),
        marker=marker,
        markersize=4.8,
        markerfacecolor=color,
        markeredgecolor=INK,
        markeredgewidth=0.65,
        linestyle="none",
        zorder=5,
    )


def quotient_key(color, marker):
    from matplotlib.lines import Line2D

    return Line2D(
        [],
        [],
        color=color,
        linewidth=1.4,
        marker=marker,
        markersize=5.2,
        markerfacecolor=color,
        markeredgecolor=INK,
        markeredgewidth=0.65,
    )
