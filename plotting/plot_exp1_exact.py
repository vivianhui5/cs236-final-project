"""Plots for experiments/exp1_exact.py. Heatmap cells are drawn at their true lambda widths.

Usage: python plotting/plot_exp1_exact.py [results_name], default exp1_exact.
"""

import json
import sys

import numpy as np

from common import facet_grid, fmt_theta, load, save
from monoculture import lam_breakpoints
from monoculture.analysis import best_response_curves
from monoculture.io import RESULTS_DIR

EXP = sys.argv[1] if len(sys.argv) > 1 else "exp1_exact"
HEATMAP_THETAS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def interval_edges(n):
    # Cell edges for the interval actions: 0, every breakpoint, 1.
    return np.concatenate([[0.0], lam_breakpoints(n), [1.0]])


def heatmaps(grid, n, thetas):
    edges = interval_edges(n)
    fig, axes = facet_grid(2, len(thetas), width=3.6, height=3.4)
    for col, theta_p in enumerate(thetas):
        g = grid[np.isclose(grid.theta_private, theta_p)]
        # Tie points have zero width, so the color layer shows interval actions only.
        cells = g[~g.lam1_tie & ~g.lam2_tie]
        lams = np.sort(cells.lam1.unique())
        br1, br2 = best_response_curves(g)
        opt = g.loc[g.W.idxmax()]
        nash = g[g.is_nash]
        for row, metric in enumerate(["W", "jaccard"]):
            ax = axes[row, col]
            z = cells.pivot(index="lam2", columns="lam1", values=metric).loc[lams, lams].to_numpy()
            im = ax.pcolormesh(edges, edges, z, cmap="viridis", shading="flat")
            fig.colorbar(im, ax=ax, fraction=0.046)
            ax.plot(br1.lam1, br1.lam2, "w-", lw=1.0, label="BR of firm 1")
            ax.plot(br2.lam1, br2.lam2, "w--", lw=1.0, label="BR of firm 2")
            ax.scatter(nash.lam1, nash.lam2, marker="o", s=36, facecolors="none", edgecolors="red",
                       lw=1.2, label="Nash")
            ax.scatter([opt.lam1], [opt.lam2], marker="*", s=120, c="orange", edgecolors="k",
                       lw=0.4, label="max W", zorder=5)
            ax.set_aspect("equal")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(False)
            name = "W" if metric == "W" else "Jaccard"
            ax.set_title(f"{name}, $\\theta_{{priv}}$={fmt_theta(theta_p)}")
            ax.set_xlabel(r"$\lambda_1$ (weight on public)")
            ax.set_ylabel(r"$\lambda_2$")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    g0 = grid.iloc[0]
    fig.suptitle(f"Exact actions, n={n}, m=2, k={g0.k}, $\\theta_{{public}}$={fmt_theta(g0.theta_public)}")
    save(fig, EXP, "heatmaps.png")


def summary_plots(summary, grid):
    s = summary[summary.actions == "all"].sort_values("theta_private").reset_index(drop=True)
    si = summary[summary.actions == "intervals"].sort_values("theta_private").reset_index(drop=True)
    x = s.theta_private
    fig, axes = facet_grid(4, 1, width=6.4, height=2.6)

    ax = axes[0, 0]
    ax.plot(x, s.W_opt / s.W_public, "-", lw=2, label="welfare max")
    ax.plot(x, s.W_nash_mean / s.W_public, "--", lw=2, label="Nash (mean over profiles)")
    ax.plot(x, s.W_private / s.W_public, ":", lw=2, label="all private")
    band = s.W_se / s.W_public
    ax.fill_between(x, 1 - band, 1 + band, color="0.6", alpha=0.3, lw=0, label="all public ± 1 SE")
    ax.axhline(1, c="k", lw=0.8)
    ax.set_ylabel("W / W(all public)")
    ax.legend(fontsize=7, ncol=2)

    ax = axes[1, 0]
    nash = grid[grid.is_nash]
    rng = nash.groupby("theta_private").agg(lo=("lam1", "min"), hi=("lam1", "max"),
                                           lo2=("lam2", "min"), hi2=("lam2", "max"))
    lo = np.minimum(rng.lo, rng.lo2)
    hi = np.maximum(rng.hi, rng.hi2)
    ax.fill_between(rng.index, lo, hi, color="C1", alpha=0.25, lw=0, label="Nash range (both firms)")
    ax.plot(x, s.lam1_opt, "o", ms=3, c="C0", label=r"welfare max $\lambda_1$")
    ax.plot(x, s.lam2_opt, "s", ms=3, c="C0", mfc="none", label=r"welfare max $\lambda_2$")
    ax.plot(x, s.lam_sym_opt, "-", c="C2", lw=1.5, label=r"best symmetric $\lambda$")
    ax.axhline(0.5, c="k", lw=0.6, ls=":")
    ax.set_ylim(0.3, 0.8)
    ax.set_ylabel(r"$\lambda$ (weight on public)")
    ax.legend(fontsize=7, ncol=2)

    ax = axes[2, 0]
    ax.plot(x, s.jaccard_at_opt, "-", lw=2, label="at welfare max")
    ax.plot(x, s.jaccard_max, "--", lw=2, label="best blend")
    ax.plot(x, s.jaccard_public_topk, ":", c="k", lw=1.5, label="public top-2")
    ax.set_ylabel("Jaccard with true top-2")
    ax.legend(fontsize=7)

    ax = axes[3, 0]
    ax.plot(x, (s.W_opt.values - si.W_opt.values) / s.W_se, "-", lw=2, c="C4")
    ax.axhline(0, c="k", lw=0.8)
    ax.set_ylim(-0.5, 1.5)
    ax.set_ylabel("tie-point advantage\n(W SEs)")
    ax.set_xlabel(r"$\theta_{private}$ ($\theta_{public}$ = 1; higher = more accurate)")
    fig.suptitle("Exact actions, two firms, k=1, n=10")
    save(fig, EXP, "summary.png")


def main():
    n = json.loads((RESULTS_DIR / EXP / "config.json").read_text())["n"]
    grid = load(EXP, "grid.csv")
    summary = load(EXP, "summary.csv")
    available = grid.theta_private.unique()
    thetas = [t for t in HEATMAP_THETAS if np.isclose(available, t).any()]
    heatmaps(grid, n, thetas)
    summary_plots(summary, grid)


if __name__ == "__main__":
    main()
