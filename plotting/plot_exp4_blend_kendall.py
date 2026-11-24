"""Heatmaps of Kendall-tau change from blending two Mallows rankings.

Usage: python plotting/plot_exp4_blend_kendall.py [results_name], default exp4_blend_kendall_exact.
"""

import sys

import matplotlib as mpl
import numpy as np

import common

mpl.rcdefaults()

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, TwoSlopeNorm

load, save = common.load, common.save

EXP = sys.argv[1] if len(sys.argv) > 1 else "exp4_blend_kendall_exact"


def _square(summary, column):
    thetas = np.sort(summary.theta1.unique())
    z = summary.pivot(index="theta2", columns="theta1", values=column).loc[thetas, thetas].to_numpy(dtype=float)
    return thetas, z


def _theta1_better(z):
    # Rows are theta2, columns are theta1. Keep theta1 >= theta2, the lower triangle.
    out = np.array(z, dtype=float, copy=True)
    i = np.arange(out.shape[0])
    out[i[:, None] > i[None, :]] = np.nan
    return out


def _gain_colors():
    # 0 through the shared maximum uses viridis on both panels.
    # Below 0, panel 1 leaves that scale and fades to red.
    viridis = plt.get_cmap("viridis")(np.linspace(0, 1, 256))
    red = np.array([0.65, 0.05, 0.08, 1.0])
    negative = np.linspace(red, viridis[0], 256)
    cmap = ListedColormap(np.vstack([negative, viridis]))
    cmap.set_bad("white")
    return cmap


def _pos_colors():
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("white")
    return cmap


def _lam_colors():
    cmap = plt.get_cmap("plasma").copy()
    cmap.set_bad("white")
    return cmap


def _fmt(v, percent):
    text = f"{v:.2f}"
    return text + "%" if percent else text


def _bar_pos(v, lo, hi, signed):
    if not signed:
        return (v - lo) / (hi - lo) if hi > lo else 0.5
    if v >= 0:
        return 0.5 + 0.5 * v / hi
    return 0.5 * (v - lo) / (0.0 - lo)


def _ticks(lo, hi, signed):
    span = hi - lo
    if span <= 0:
        return np.array([lo])
    raw = np.array([0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 20, 25, 50, 100], dtype=float)
    step = raw[min(np.searchsorted(raw, span / 4), len(raw) - 1)]
    start, stop = np.ceil(lo / step) * step, np.floor(hi / step) * step
    interior = list(np.arange(start, stop + step * 0.5, step)) if stop >= start - 1e-12 else []
    if signed and lo < 0 < hi:
        interior.append(0.0)
    chosen = [lo, hi]
    for t in interior:
        if all(abs(_bar_pos(t, lo, hi, signed) - _bar_pos(k, lo, hi, signed)) > 0.08 for k in chosen):
            chosen.append(float(t))
    return np.array(sorted(chosen))


def _heat(ax, thetas, z, cmap, norm=None, vmin=None, vmax=None, zero=False):
    step = float(np.diff(thetas).mean()) if len(thetas) > 1 else 1.0
    extent = [thetas[0] - step / 2, thetas[-1] + step / 2, thetas[0] - step / 2, thetas[-1] + step / 2]
    im = ax.imshow(
        z, origin="lower", extent=extent, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax,
        aspect="equal", interpolation="nearest",
    )
    if zero:
        ax.contour(thetas, thetas, np.ma.masked_invalid(z), levels=[0], colors="k", linewidths=0.6)
    ax.set_xlabel(r"$\theta_1$")
    ax.set_ylabel(r"$\theta_2$")
    return im


def _three(summary, eq, best, lam, name, percent=False):
    thetas, eq = _square(summary, eq)
    _, best = _square(summary, best)
    _, lam = _square(summary, lam)
    eq, best, lam = _theta1_better(eq), _theta1_better(best), _theta1_better(lam)
    top = float(max(np.nanmax(eq), np.nanmax(best)))
    lo_eq = float(np.nanmin(eq))
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.0), layout="constrained")
    panels = [
        (axes[0], eq, _gain_colors(), TwoSlopeNorm(vmin=lo_eq, vcenter=0.0, vmax=top), None, None, True,
         r"$\lambda = 0.5$", lo_eq, top, True),
        (axes[1], best, _pos_colors(), None, 0.0, top, False,
         r"best $\lambda$", 0.0, top, False),
        (axes[2], lam, _lam_colors(), None, float(np.nanmin(lam)), float(np.nanmax(lam)), False,
         r"$\lambda^*$", float(np.nanmin(lam)), float(np.nanmax(lam)), False),
    ]
    for ax, z, cmap, norm, vmin, vmax, zero, title, lo, hi, signed in panels:
        im = _heat(ax, thetas, z, cmap, norm=norm, vmin=vmin, vmax=vmax, zero=zero)
        ticks = _ticks(lo, hi, signed)
        bar = fig.colorbar(im, ax=ax, fraction=0.046, ticks=ticks)
        as_percent = percent and ax is not axes[2]
        bar.ax.set_yticklabels([_fmt(t, as_percent) for t in ticks])
        ax.set_title(title)
    save(fig, EXP, name)


def main():
    summary = load(EXP, "summary.csv")
    _three(summary, "delta_eq", "delta_best", "lam_best", "improvement.png")
    summary = summary.copy()
    summary["rel_eq"] *= 100
    summary["rel_best"] *= 100
    _three(summary, "rel_eq", "rel_best", "lam_best", "improvement_relative.png", percent=True)


if __name__ == "__main__":
    main()
