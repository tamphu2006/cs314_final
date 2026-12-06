"""Shared figure style: one fixed color + marker per policy across every figure."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#8a8a8a"

# categorical slots, fixed order (validated reference palette)
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

# entity -> color: a policy keeps its color in every figure
POLICY_STYLE = {
    "DP": dict(color=SLOT[0], marker="D"),
    "NetVOI": dict(color=SLOT[1], marker="o"),
    "EIG": dict(color=SLOT[2], marker="^"),
    "Random": dict(color=SLOT[3], marker="v"),
    "Immediate": dict(color=NEUTRAL, marker="s"),
}
# conditions use later slots so they never collide with policy colors
COND_COLOR = {"D1": SLOT[4], "D2": SLOT[5], "D3": SLOT[6]}


def family(name):
    for k in ("DP", "NetVOI", "EIG", "Random", "Immediate"):
        if name.startswith(k):
            return k
    return "Immediate"


def style(name):
    return POLICY_STYLE[family(name)]


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.labelsize": 9.5, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
        "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 8.5, "lines.linewidth": 2.0,
        "lines.markersize": 6,
    })


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
