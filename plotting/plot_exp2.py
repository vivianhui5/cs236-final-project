"""Figure for experiments/exp2.py: recall and welfare against the shared weight, per m.

Usage: python plotting/plot_exp2.py [results_name], default exp2.
Each column is one m. Its cells are the intervals between that pool's tie points, drawn at
their true lambda widths. (a) is recall minus the all-public recall (the public top m*k).
(b) is the share of the welfare gap between all-public and the true top m*k that is closed.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from monoculture import lam_breakpoints
from style import DIVERGING, INK, SERIES, load, save

EXP = sys.argv[1] if len(sys.argv) > 1 else "exp2"


def with_gains(sweep):
    w = sweep.copy()
    pub = w[np.isclose(w.lam, 1)].set_index("m")
    w["recall_gain"] = w.recall - w.m.map(pub.recall)
    w["gap_closed"] = (w.W - w.m.map(pub.W)) / (w.W / w.efficiency - w.m.map(pub.W))
    return w


def interval_cells(g):
    # Drop tie-point actions (zero width). The CSV round trip breaks exact float equality.
    bp = lam_breakpoints(int(g.n.iloc[0]))
    lam = g.lam.to_numpy()
    i = np.clip(np.searchsorted(bp, lam), 0, len(bp) - 1)
    is_tie = (np.isclose(lam, bp[i], rtol=0, atol=1e-9)
              | np.isclose(lam, bp[np.clip(i - 1, 0, None)], rtol=0, atol=1e-9))
    return np.concatenate([[0.0], bp, [1.0]]), g[~is_tie]


def panel(fig, ax, w, summary, col, cb_label, title, best_label):
    ms = sorted(w.m.unique())
    cols = [interval_cells(w[w.m == m].sort_values("lam")) for m in ms]
    lim = max(c[col].max() for _, c in cols)
    vmin = min(c[col].min() for _, c in cols)
    for i, (edges, cells) in enumerate(cols):
        im = ax.pcolormesh([i - 0.5, i + 0.5], edges, cells[col].to_numpy()[:, None], cmap=DIVERGING,
                           vmin=-lim, vmax=lim, shading="flat", rasterized=True)
    xs = np.arange(len(ms))
    s = summary.set_index("m").reindex(ms)
    kind = s.nash_kind.to_numpy()
    # No Nash at all: the best response jumps across between two adjacent actions; mark the
    # middle of that bracket.
    ne = np.where(kind == "none", (s.bracket_lo + s.bracket_hi) / 2, s.lam_nash)
    nash = SERIES["nash"]
    ax.plot(xs, ne, color="white", lw=2.6, zorder=2)
    ax.plot(xs, ne, color=nash["color"], ls=nash["ls"], lw=1.2, zorder=3)
    for k, face in (("exact", "white"), ("epsilon", "0.6")):
        ax.scatter(xs[kind == k], ne[kind == k], marker="D", s=26, facecolors=face,
                   edgecolors=nash["color"], lw=1.2, zorder=5)
    ax.scatter(xs[kind == "none"], ne[kind == "none"], marker="X", s=40, color=nash["color"],
               edgecolors="white", lw=0.6, zorder=5)
    opt = SERIES["optimal"]
    ax.plot(xs, s.lam_opt, color=opt["color"], marker="*", ms=10, mfc=opt["color"], mec="white",
            mew=0.6, lw=1.0, zorder=6)
    if col == "recall_gain":
        best = [cells.lam.iloc[int(np.argmax(cells[col].to_numpy()))] for _, cells in cols]
        ax.plot(xs, best, color=INK, ls=":", marker="o", ms=3, lw=1.0, zorder=4)
    ax.set(xticks=xs, xticklabels=[str(m) for m in ms], xlim=(-0.5, len(ms) - 0.5), ylim=(0, 1),
           xlabel=r"number of firms $m$")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.06, extend="min" if vmin < -lim else "neither")
    cb.set_label(cb_label)
    cb.formatter = plt.FuncFormatter(lambda v, _: "0" if abs(v) < 1e-9 else f"{100 * v:+.0f}".replace("-", "−"))
    cb.update_ticks()
    ax.set_title(title, loc="left")


def main():
    sweep, summary = load(EXP, "sweep.csv"), load(EXP, "summary.csv")
    w = with_gains(sweep)
    r = summary.iloc[0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 3.0), layout="constrained")
    panel(fig, a, w, summary, "recall_gain", "recall gain over all-public (pp)", "(a) Recall",
          "best for recall")
    panel(fig, b, w, summary, "gap_closed", "welfare gap closed vs. all-public (%)", "(b) Welfare",
          "optimal")
    a.set_ylabel(r"shared weight on public ranking $\lambda$")
    setting = (rf"$k={r.k}$, $\theta_{{\mathrm{{pub}}}}={r.theta_public:g}$, "
               rf"$\theta_{{\mathrm{{priv}}}}={r.theta_private:g}$")
    setting += rf", $n = mk/{r.hire_fraction:g}$" if "hire_fraction" in summary else rf", $n={r.n}$"
    fig.suptitle(f"Every firm uses the same weight ({setting})")
    nash = SERIES["nash"]
    handles = [
        Line2D([0], [0], color=SERIES["optimal"]["color"], marker="*", ms=9, mec="white", lw=1.0,
               label="optimal"),
        Line2D([0], [0], color=INK, ls=":", marker="o", ms=3, lw=1.0, label="best for recall"),
        Line2D([0], [0], color=nash["color"], ls=nash["ls"], marker="D", ms=5, mfc="white",
               label="symmetric Nash"),
    ]
    if (summary.nash_kind == "epsilon").any():
        handles.append(Line2D([0], [0], color="none", marker="D", ms=5, mfc="0.6", mec=nash["color"],
                              label=SERIES["nash_eps"]["label"]))
    if (summary.nash_kind == "none").any():
        handles.append(Line2D([0], [0], color="none", marker="X", ms=6, mfc=nash["color"], mec="white",
                              label="no Nash: best response jumps across here"))
    fig.legend(handles=handles, loc="outside lower center", ncol=2)
    save(fig, EXP, "heatmaps")


if __name__ == "__main__":
    main()
