"""Shared figure style: fonts, colors, series labels, colormaps, loading, saving.

Every plot script takes its look from here. A concept (optimal, symmetric Nash, all-public, ...)
has one color, line style, marker, and label in every figure.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from monoculture.io import REPO_ROOT, RESULTS_DIR

# Matplotlib's default font (DejaVu Sans) everywhere.
plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "axes.linewidth": 0.6,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

BLUE, ORANGE, DARK, GREEN = "#2a78d6", "#eb6834", "#52514e", "#1baf7a"
PURPLE, RED, LIGHT = "#7b4fbf", "#d1453b", "#a5a39d"
INK, MUTED = "#0b0b0b", "0.35"  # plain data lines and annotation text

# One entry per concept. `line` is for curves, `marker` for points on heatmaps.
SERIES = {
    "optimal": dict(label="optimal", color=BLUE, ls="-", marker="o", heat_marker="*"),
    "nash": dict(label="symmetric Nash", color=ORANGE, ls="--", marker="D", heat_marker="o"),
    # Shown only where no exact Nash exists: no deviation gains more than one SE of that gain.
    "nash_eps": dict(label=r"$\varepsilon$-Nash (no exact Nash)", color=ORANGE, ls="none",
                     marker="D"),
    "public": dict(label=r"all-public ($\lambda = 1$)", color=DARK, ls="-", marker=None),
    "private": dict(label=r"all-private ($\lambda = 0$)", color=GREEN, ls="-.", marker=None),
    "best_response": dict(label="best response", color=PURPLE, ls="-", marker="^"),
    "noisy": dict(label="noisy firm", color=RED, ls="-", marker="D"),
    "others": dict(label="other firms", color=LIGHT, ls="-", marker="o"),
}

SERIES["recall_best"] = dict(label="best for recall", color=INK, ls=":", marker="o")


def theta(name, value=None):
    # theta_priv, theta_pub, ... with a roman subscript, optionally "= value".
    sym = rf"\theta_{{\mathrm{{{name}}}}}"
    return f"${sym}$" if value is None else f"${sym} = {float(value):g}$"


LAM_LABEL = r"weight on public ranking, $\lambda$"


def acc_label(theta_pub):
    return f"private accuracy {theta('priv')}  ({theta('pub', theta_pub)})"


def setting(**kw):
    # "(n = 10, k = 1, theta_pub = 1)" for figure titles. Keys starting with theta_ are typeset.
    parts = [theta(k[6:], v) if k.startswith("theta_") else f"${k} = {v:g}$" for k, v in kw.items()]
    return "(" + ", ".join(parts) + ")"


SEQUENTIAL = plt.get_cmap("viridis").copy()  # levels: W, recall, Kendall tau
SEQUENTIAL.set_bad("white")
# Differences, centered at 0: magenta for losses, green for gains (colorblind-safe PiYG). Neither
# end is a series color, so the blue and orange markers stand out.
DIVERGING = LinearSegmentedColormap.from_list(
    "diverging", ["#8e0152", "#de77ae", "#f7f7f7", "#7fbc41", "#276419"])
DIVERGING.set_bad("white")


def equal_lam_colors(keys):
    # Light-to-dark gray ramp for a family of fixed shared weights.
    shades = np.linspace(0.75, 0.2, max(len(keys), 2))
    return {k: str(round(s, 3)) for k, s in zip(keys, shades)}


def line_kw(key, **override):
    s = SERIES[key]
    kw = dict(color=s["color"], ls=s["ls"], lw=1.6)
    if s["marker"]:
        kw.update(marker=s["marker"], ms=3.2)
    if key == "nash":
        kw.update(mfc="white", mew=1.0)
    if key == "nash_eps":
        kw.update(mfc="0.6", mew=1.0, ms=4.5)
    kw.update(override)
    return kw


def handle(key, **override):
    return Line2D([0], [0], label=SERIES[key]["label"], **line_kw(key, **override))


def heat_point(ax, x, y, key, size=60):
    # Optimal / Nash markers on a heatmap: series color with a white outline.
    s = SERIES[key]
    filled = key != "nash"
    ax.scatter(x, y, marker=s["heat_marker"], s=size * (2 if s["heat_marker"] == "*" else 1),
               facecolors=s["color"] if filled else "none", edgecolors=s["color"] if not filled else "white",
               linewidths=1.4 if not filled else 0.6, zorder=5, label=s["label"])
    if not filled:  # white halo behind the open circle
        ax.scatter(x, y, marker="o", s=size, facecolors="none", edgecolors="white", linewidths=2.8,
                   zorder=4)


def broken_scale(ax, brk, factor):
    # One continuous y-axis: linear above `brk`, compressed by `factor` below it.
    fwd = lambda y: np.where(y >= brk, y, brk + (y - brk) * factor)
    inv = lambda y: np.where(y >= brk, y, brk + (y - brk) / factor)
    ax.set_yscale("function", functions=(fwd, inv))
    ax.axhline(brk, color="0.8", lw=0.5, ls=":", zorder=1)
    kw = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=7, linestyle="none", color="k", mew=0.8,
              clip_on=False, transform=ax.get_yaxis_transform())
    ax.plot([0, 0], [brk, brk], **kw)


def results_path(exp, name):
    return RESULTS_DIR / exp / name


def load(exp, name):
    path = results_path(exp, name)
    if not path.exists():
        raise SystemExit(f"{path.relative_to(REPO_ROOT)} not found; run the matching experiment first")
    return pd.read_csv(path)


def save(fig, exp, name):
    # PNG only.
    path = RESULTS_DIR / exp / "figures" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path.relative_to(REPO_ROOT)}")


def fmt_theta(value):
    return f"{float(value):.4g}"
