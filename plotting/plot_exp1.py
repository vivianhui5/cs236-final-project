"""Figures for experiments/exp1.py: welfare, summary, and heatmaps.

Usage: python plotting/plot_exp1.py [results_name], default exp1.
welfare.png and summary.png read summary.csv only. The heatmaps need grid.csv (gitignored).
"""

import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from monoculture import lam_breakpoints
from monoculture.analysis import best_response_curves
from style import (INK, MUTED, SEQUENTIAL, SERIES, broken_scale, fmt_theta, handle, heat_point,
                   line_kw, load, results_path, save)

EXP = sys.argv[1] if len(sys.argv) > 1 else "exp1"
HEATMAP_THETAS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
# welfare.png panel (a): one y-axis, linear above BREAK (%), compressed below it for all-private.
BREAK = -4.0


def heatmaps(grid, n, thetas):
    edges = np.concatenate([[0.0], lam_breakpoints(n), [1.0]])
    fig, axes = plt.subplots(2, len(thetas), figsize=(2.6 * len(thetas), 5.2), layout="constrained",
                             squeeze=False)
    for col, theta_p in enumerate(thetas):
        g = grid[np.isclose(grid.theta_private, theta_p)]
        # Tie points have zero width, so the color layer shows interval actions only.
        cells = g[~g.lam1_tie & ~g.lam2_tie]
        lams = np.sort(cells.lam1.unique())
        br1, br2 = best_response_curves(g)
        opt = g.loc[g.W.idxmax()]
        nash = g[g.is_nash]
        for row, (metric, name) in enumerate([("W", "W"), ("recall", "recall")]):
            ax = axes[row, col]
            z = cells.pivot(index="lam2", columns="lam1", values=metric).loc[lams, lams].to_numpy()
            im = ax.pcolormesh(edges, edges, z, cmap=SEQUENTIAL, shading="flat", rasterized=True)
            fig.colorbar(im, ax=ax, fraction=0.046)
            ax.plot(br1.lam1, br1.lam2, color="white", lw=1.0, label="best response, firm 1")
            ax.plot(br2.lam1, br2.lam2, color="white", lw=1.0, ls="--", label="best response, firm 2")
            if (nash.nash_kind == "exact").all():
                ax.scatter(nash.lam1, nash.lam2, s=30, color=SERIES["nash"]["color"],
                           edgecolors="white", lw=0.4, zorder=4)
            else:  # no exact Nash at this accuracy: epsilon-Nash profiles
                ax.scatter(nash.lam1, nash.lam2, s=30, facecolors="0.6",
                           edgecolors=SERIES["nash"]["color"], lw=0.6, zorder=4)
            heat_point(ax, [opt.lam1], [opt.lam2], "optimal")
            ax.set(aspect="equal", xlim=(0, 1), ylim=(0, 1),
                   title=f"{name}, $\\theta_{{priv}}$={fmt_theta(theta_p)}",
                   xlabel=r"$\lambda_1$ (weight on public)", ylabel=r"$\lambda_2$")
            ax.grid(False)
    handles = [
        Line2D([0], [0], color=INK, lw=1.0, label="best response, firm 1"),
        Line2D([0], [0], color=INK, lw=1.0, ls="--", label="best response, firm 2"),
        Line2D([0], [0], color="none", marker="o", ms=6, mfc=SERIES["nash"]["color"], mec="white",
               label="Nash profile"),
        Line2D([0], [0], color="none", marker="*", ms=10, mfc=SERIES["optimal"]["color"],
               mec="white", label="optimal"),
    ]
    if (grid.nash_kind != "exact").any():
        handles.append(Line2D([0], [0], color="none", marker="o", ms=4, mfc="0.6",
                              mec=SERIES["nash"]["color"], label=SERIES["nash_eps"]["label"]))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles))
    g0 = grid.iloc[0]
    fig.suptitle(f"Two firms, n={n}, k={g0.k}, $\\theta_{{public}}$={fmt_theta(g0.theta_public)}")
    save(fig, EXP, "heatmaps")


def summary_figure(s, n, k):
    x = s.theta_private
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 7.0), layout="constrained", sharex=True)

    ax = axes[0]
    band = s.W_se / s.W_public
    ax.fill_between(x, 1 - band, 1 + band, color=SERIES["public"]["color"], alpha=0.15, lw=0,
                    label="all-public ± 1 SE")
    ax.axhline(1, **line_kw("public", lw=1.0))
    ax.plot(x, s.W_opt / s.W_public, **line_kw("optimal", marker=None), label="optimal (any profile)")
    ax.plot(x, s.W_sym_nash / s.W_public, **line_kw("nash", marker=None), label="symmetric Nash")
    ax.plot(x, s.W_private / s.W_public, **line_kw("private"), label=SERIES["private"]["label"])
    ax.set_ylabel("W / W(all-public)")
    ax.legend(fontsize=7, ncol=2)

    ax = axes[1]
    ax.fill_between(x, s.nash_lam_min, s.nash_lam_max, color=SERIES["nash"]["color"], alpha=0.18, lw=0,
                    label="range of Nash weights")
    ax.plot(x, s.lam1_opt, "o", ms=3, color=SERIES["optimal"]["color"], label=r"optimal $\lambda_1$")
    ax.plot(x, s.lam2_opt, "s", ms=3, color=SERIES["optimal"]["color"], mfc="none",
            label=r"optimal $\lambda_2$")
    ax.plot(x, s.lam_sym_opt, **line_kw("optimal", marker=None, lw=1.2), label="optimal symmetric")
    ax.plot(x, s.lam_sym_nash, **line_kw("nash", ms=2.5), label="symmetric Nash")
    eps = (s.sym_nash_kind == "epsilon").to_numpy()
    if eps.any():
        ax.plot(x[eps], s.lam_sym_nash[eps], **line_kw("nash_eps"), label=SERIES["nash_eps"]["label"])
    ax.set_ylabel(r"$\lambda$ (weight on public)")
    ax.legend(fontsize=7, ncol=2)

    ax = axes[2]
    ax.plot(x, s.recall_at_opt, **line_kw("optimal", marker=None), label="at optimal")
    ax.plot(x, s.recall_max, color=INK, lw=1.2, ls=":", label="best blend for recall")
    ax.plot(x, s.recall_public_topk, **line_kw("public", lw=1.2), label=f"public top-{2 * k}")
    ax.set_ylabel(f"recall of true top-{2 * k}")
    ax.legend(fontsize=7)
    ax.set_xlabel(r"$\theta_{private}$")
    fig.suptitle(f"Two firms, n={n}, k={k}, $\\theta_{{public}}$={fmt_theta(s.theta_public.iloc[0])}")
    save(fig, EXP, "summary")


def welfare_figure(s):
    s = s.sort_values("theta_private")
    x = s.theta_private.to_numpy()
    pct = lambda w: 100 * (np.asarray(w) / s.W_public.to_numpy() - 1)
    every = max(1, len(x) // 20)
    missing = s.lam_sym_nash.isna()
    if missing.any():
        print(f"  note: no symmetric Nash, exact or epsilon, at theta_private = "
              f"{s.theta_private[missing].round(3).tolist()}; left as gaps")
    eps = (s.sym_nash_kind == "epsilon").to_numpy()

    fig, axes = plt.subplot_mosaic([["A", "B"], ["G", "D"]], figsize=(6.75, 3.9), layout="constrained",
                                   gridspec_kw={"height_ratios": [3.0, 1.5]})
    axA, axB, axG, axD = axes["A"], axes["B"], axes["G"], axes["D"]
    axA.sharex(axG)
    axB.sharex(axD)

    # (a) Welfare relative to all-public, on one continuous axis with a compressed lower part.
    y_opt, y_ne, y_priv = pct(s.W_sym_opt), pct(s.W_sym_nash), pct(s.W_private)
    hi = float(np.ceil(np.nanmax([y_opt.max(), np.nanmax(y_ne), 0]))) + 0.5
    lo = float(np.floor(y_priv.min() / 10) * 10)
    if min(y_opt.min(), np.nanmin(y_ne)) < BREAK:
        raise SystemExit(f"optimal or Nash welfare falls below the axis break at {BREAK}%")
    factor = 0.35 * (hi - BREAK) / (BREAK - lo) if lo < BREAK else 1.0
    broken_scale(axA, BREAK, factor)
    axA.axhline(0, **line_kw("public"), zorder=2)
    axA.plot(x, y_priv, **line_kw("private"), zorder=2)
    axA.plot(x, y_ne, **line_kw("nash"), zorder=3, markevery=every)
    axA.plot(x[eps], y_ne[eps], **line_kw("nash_eps"), zorder=5)
    axA.plot(x, y_opt, **line_kw("optimal"), zorder=4, markevery=every)
    axA.set_ylim(lo, hi)
    step = 1 if hi <= 4 else 2
    low_step = 20 if lo <= -40 else 10
    ticks = list(np.arange(-low_step, lo - 1, -low_step)[::-1]) + list(
        np.arange(-step * np.floor(-BREAK / step), hi, step))
    axA.set_yticks(ticks)
    axA.set_yticklabels([f"{t:g}".replace("-", "−") for t in ticks])
    axA.set_ylabel(r"$W / W(\mathbf{1}) - 1$ (%)")
    axA.set_title("(a) Social welfare", loc="left")
    axA.tick_params(labelbottom=False)

    # (b) The symmetric weights, each with the band of weights that give identical outcomes.
    axB.axhline(1, **line_kw("public"), zorder=2)
    axB.axhline(0, **line_kw("private"), zorder=2)
    for key, col in (("nash", "lam_sym_nash"), ("optimal", "lam_sym_opt")):
        axB.fill_between(x, s[f"{col}_lo"], s[f"{col}_hi"], color=SERIES[key]["color"], alpha=0.18,
                         lw=0, step="mid", zorder=1)
    axB.text(x[0] + 0.015 * (x[-1] - x[0]), 0.06, "bands: weights with identical outcomes",
             fontsize=6.5, color=MUTED, ha="left", va="bottom")
    axB.plot(x, s.lam_sym_nash, **line_kw("nash"), zorder=3, markevery=every)
    axB.plot(x[eps], s.lam_sym_nash.to_numpy()[eps], **line_kw("nash_eps"), zorder=5)
    axB.plot(x, s.lam_sym_opt, **line_kw("optimal"), zorder=4, markevery=every)
    axB.set_ylim(-0.06, 1.06)
    axB.set_ylabel(r"weight on public ranking, $\lambda$")
    axB.set_title("(b) Symmetric blending weight", loc="left")
    axB.tick_params(labelbottom=False)

    # Strip under (a): the Nash shortfall in percentage points, against 1 SE of W.
    gap = y_opt - y_ne
    se = 100 * s.W_se.to_numpy() / s.W_public.to_numpy()
    axG.fill_between(x, 0, se, color="0.85", lw=0, zorder=0, step="mid")
    axG.text(0.01, 0.97, r"grey band: 1 s.e. of $W$", transform=axG.transAxes, fontsize=6.5,
             color=MUTED, ha="left", va="top")
    axG.axhline(0, color=SERIES["public"]["color"], lw=0.6, zorder=1)
    axG.plot(x, gap, color=INK, lw=1.2, drawstyle="steps-mid", zorder=3)
    axG.set_ylim(-0.03, max(np.nanmax(gap), se.max()) * 1.25)
    axG.set_ylabel(r"$W^{\mathrm{opt}} - W^{\mathrm{NE}}$ (pp)")

    # Strip under (b): gap between the Nash and optimal bands, 0 when they overlap.
    above = np.maximum(s.lam_sym_nash_lo - s.lam_sym_opt_hi, 0)
    below = np.minimum(s.lam_sym_nash_hi - s.lam_sym_opt_lo, 0)
    dlam = (above + below).to_numpy()
    axD.axhline(0, color=SERIES["public"]["color"], lw=0.6, zorder=1)
    axD.plot(x, dlam, color=INK, lw=1.2, drawstyle="steps-mid", zorder=3)
    span = max(np.nanmax(np.abs(dlam)), 0.02) * 1.35
    axD.set_ylim(-span, span)
    axD.set_ylabel(r"$\lambda^{\mathrm{NE}} - \lambda^{\mathrm{opt}}$")

    xlabel = rf"private accuracy $\theta_{{\mathrm{{priv}}}}$  ($\theta_{{\mathrm{{pub}}}} = {s.theta_public.iloc[0]:g}$)"
    for ax in (axG, axD):
        ax.set_xlim(x[0], x[-1])
        ax.set_xlabel(xlabel)
    keys = ["optimal", "nash", "public", "private"] + (["nash_eps"] if eps.any() else [])
    fig.legend(handles=[handle(k) for k in keys], loc="outside upper center", ncol=len(keys),
               handlelength=2.4, columnspacing=1.2)
    save(fig, EXP, "welfare")


def main():
    cfg = json.loads(results_path(EXP, "config.json").read_text())
    summary = load(EXP, "summary.csv")
    welfare_figure(summary)
    summary_figure(summary.sort_values("theta_private"), cfg["n"], cfg["k"])
    if results_path(EXP, "grid.csv").exists():
        grid = load(EXP, "grid.csv")
        available = grid.theta_private.unique()
        heatmaps(grid, cfg["n"], [t for t in HEATMAP_THETAS if np.isclose(available, t).any()])
    else:
        print(f"  skip heatmaps: {EXP}/grid.csv is not in the repo (make exp1 regenerates it)")


if __name__ == "__main__":
    main()
