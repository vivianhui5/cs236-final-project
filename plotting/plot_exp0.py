"""Figures for experiments/exp0.py: K&R Figure 3, equilibrium regions of the binary game.

Usage: python plotting/plot_exp0.py [results_name], default exp0. Draws equilibrium_regions.png
from equilibria.csv (exact) and equilibrium_regions_mc.png from equilibria_mc.csv, if present.
x is the private accuracy theta_H, y the public accuracy theta_A. Regions: AA (both public is
an equilibrium), HH (both private), AH (one of each), AA+HH (both). Hatched: AA is an equilibrium
but HH has higher welfare, the monoculture harm. The exact figure is drawn as smooth regions.
The Monte Carlo figure is drawn one block per grid cell, so its sampling stays visible, with the
exact boundaries dashed on top when the exact CSV exists.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from style import load, results_path, save

EXP = sys.argv[1] if len(sys.argv) > 1 else "exp0"
# Region colors sampled from K&R Figure 3, so the replication reads like the original.
REGIONS = ["AA", "AH", "HH", "AA+HH"]
COLORS = {"AA": "#d2e4cc", "AH": "#929fd8", "HH": "#ecb2b1", "AA+HH": "#f2d98a", "harm": "#7f7f7f"}
BIG = 1e9


def margins(df):
    # Columns theta_H, rows theta_A. d_a >= 0: AA is an equilibrium; d_h >= 0: HH is.
    th_h, th_a = np.sort(df.theta_h.unique()), np.sort(df.theta_a.unique())

    def grid(col):
        return df.pivot(index="theta_a", columns="theta_h", values=col).loc[th_a, th_h].to_numpy(float)

    d_a, d_h = grid("u_AA") - grid("u_HA"), grid("u_HH") - grid("u_AH")
    harm = np.minimum(d_a, grid("W_HH") - grid("W_AA"))
    return th_h, th_a, d_a, d_h, harm


def boundary_at(th_h, th_a, margin, x):
    # theta_A where margin first turns nonnegative in the column nearest theta_H = x
    col = margin[:, np.argmin(np.abs(th_h - x))]
    idx = np.flatnonzero(col >= 0)
    return th_a[idx[0]] if len(idx) else th_a[-1]


def draw_smooth(ax, th_h, th_a, d_a, d_h, harm):
    X, Y = np.meshgrid(th_h, th_a)
    ax.set_facecolor(COLORS["AA"])
    ax.contourf(X, Y, d_h, levels=[0, BIG], colors=[COLORS["HH"]])
    ax.contourf(X, Y, np.maximum(d_a, d_h), levels=[-BIG, 0], colors=[COLORS["AH"]])
    if (np.minimum(d_a, d_h) > 0).any():
        ax.contourf(X, Y, np.minimum(d_a, d_h), levels=[0, BIG], colors=[COLORS["AA+HH"]])
    if (harm > 0).any():
        ax.contourf(X, Y, harm, levels=[0, BIG], colors=[COLORS["harm"]], alpha=0.15)
        ax.contourf(X, Y, harm, levels=[0, BIG], colors="none", hatches=["\\"])


def draw_cells(ax, th_h, th_a, d_a, d_h, harm):
    code = np.where(d_a >= 0, np.where(d_h >= 0, 3, 0), np.where(d_h >= 0, 2, 1))
    edges = lambda t: np.concatenate([[t[0]], (t[:-1] + t[1:]) / 2, [t[-1]]])
    xe, ye = edges(th_h), edges(th_a)
    cmap = ListedColormap([COLORS[r] for r in REGIONS])
    ax.pcolormesh(xe, ye, code, cmap=cmap, vmin=-0.5, vmax=3.5)
    harm_cells = np.ma.masked_where(harm <= 0, np.ones_like(harm))
    ax.pcolor(xe, ye, harm_cells, cmap=ListedColormap([COLORS["harm"]]), alpha=0.15)
    ax.pcolor(xe, ye, harm_cells, facecolor="none", hatch="\\", edgecolor="none")


def label(ax, th_h, th_a, d_a):
    lo, hi = th_h[0], th_h[-1]
    span = hi - lo
    ax.text(lo + 0.25 * span, lo + 0.625 * span, "$AA$", ha="center", va="center", fontsize=12)
    ax.text(lo + 0.625 * span, lo + 0.25 * span, "$HH$", ha="center", va="center", fontsize=12)
    x_ah = lo + 0.76 * span
    a_star = boundary_at(th_h, th_a, d_a, x_ah)
    if a_star > x_ah:
        ax.text(x_ah, (x_ah + a_star) / 2 + 0.005 * span, "$AH$", ha="center", va="center",
                fontsize=12)
    x_star = lo + 0.61 * span
    ax.text(x_star, boundary_at(th_h, th_a, d_a, x_star) - 0.03 * span, "$A*$",
            ha="center", va="center", fontsize=12)
    ax.text(x_star + 0.05 * span, x_star + 0.0175 * span, "$H*$", ha="center", va="center",
            fontsize=12)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ticks = [t for t in ax.get_xticks() if lo < t <= hi]
    ax.set(xticks=ticks, yticks=ticks, xlabel=r"$\theta_H$", ylabel=r"$\theta_A$")


def figure(csv, exact_csv=None):
    th_h, th_a, d_a, d_h, harm = margins(load(EXP, csv))
    with plt.rc_context({"axes.grid": False, "axes.spines.top": True, "axes.spines.right": True,
                         "hatch.color": "#808080", "hatch.linewidth": 1.0}):
        fig, ax = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
        if exact_csv is None:
            draw_smooth(ax, th_h, th_a, d_a, d_h, harm)
            lines = (th_h, th_a, d_a, d_h)
        else:
            draw_cells(ax, th_h, th_a, d_a, d_h, harm)
            lines = None
            if results_path(EXP, exact_csv).exists():
                lines = margins(load(EXP, exact_csv))[:4]
        if lines is not None:
            X, Y = np.meshgrid(lines[0], lines[1])
            for m in lines[2:]:
                ax.contour(X, Y, m, levels=[0], colors="k", linestyles="--", linewidths=1.5)
        label(ax, th_h, th_a, d_a)
        return fig


def main():
    drawn = False
    if results_path(EXP, "equilibria.csv").exists():
        save(figure("equilibria.csv"), EXP, "equilibrium_regions")
        drawn = True
    if results_path(EXP, "equilibria_mc.csv").exists():
        save(figure("equilibria_mc.csv", exact_csv="equilibria.csv"), EXP, "equilibrium_regions_mc")
        drawn = True
    if not drawn:
        load(EXP, "equilibria.csv")  # exits with the "run the experiment first" message


if __name__ == "__main__":
    main()
