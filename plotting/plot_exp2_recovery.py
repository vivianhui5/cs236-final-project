"""Recovery heatmaps for the exact-lambda shared-weight experiment.

Recovery is recall: the share of the true top ell = m*k candidates that are hired.
The public baseline is the lam = 1 row, which hires the public top ell.

Usage: python plotting/plot_exp2_recovery.py [results_name]
Default: exp2_exact_fixed_fraction.
Writes recovery_heatmap, recovery_heatmap_welfare, and recovery_heatmaps.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from common import load
from monoculture import lam_breakpoints
from monoculture.io import REPO_ROOT, RESULTS_DIR

EXP = sys.argv[1] if len(sys.argv) > 1 else "exp2_exact_fixed_fraction"
MINUS = "−"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})


def save(fig, name):
    out = RESULTS_DIR / EXP / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
        print(f"  wrote {(out / f'{name}.{ext}').relative_to(REPO_ROOT)}")
    plt.close(fig)


def exact_heatmap_data(sweep):
    w = sweep.copy()
    w["rec"] = w.overlap / (w.m * w.k)
    pub = w[np.isclose(w.lam, 1)].set_index("m")
    w["recall_gain"] = w.rec - w.m.map(pub.rec)
    w["gap_closed"] = (w.W - w.m.map(pub.W)) / (w.W / w.efficiency - w.m.map(pub.W))
    return w


def draw_exact_heatmap(fig, ax, w, summary, col, cb_label, title, unit):
    """Each m is one column. Its cells are the intervals between that pool's tie points,
    drawn at their true lambda widths; zero-width tie points are not drawn."""
    ms = sorted(w.m.unique())
    cols = []
    for m in ms:
        g = w[w.m == m].sort_values("lam")
        bp = lam_breakpoints(int(g.n.iloc[0]))
        # CSV round-trip breaks exact float equality with the rational breakpoints.
        nearest = np.clip(np.searchsorted(bp, g.lam), 0, len(bp) - 1)
        left = np.clip(nearest - 1, 0, len(bp) - 1)
        lam = g.lam.to_numpy()
        is_tie = np.isclose(lam, bp[nearest], rtol=0, atol=1e-9) | np.isclose(lam, bp[left], rtol=0, atol=1e-9)
        cells = g[~is_tie]
        cols.append((np.concatenate([[0.0], bp, [1.0]]), cells[col].to_numpy(), g))
    vals = np.concatenate([c[1] for c in cols])
    lim = vals.max()
    for i, (edges, v, _) in enumerate(cols):
        im = ax.pcolormesh([i - 0.5, i + 0.5], edges, v[:, None], cmap="RdBu", vmin=-lim, vmax=lim,
                           shading="flat")
    xs = np.arange(len(ms))
    best = [g.lam.iloc[int(np.argmax(g[col].to_numpy()))] for _, _, g in cols]
    ax.plot(xs, best, color="k", marker="*", ms=7, lw=0.8, zorder=4)
    s = summary.set_index("m").reindex(ms)
    exact = s.nash_found.to_numpy(bool)
    # No exact symmetric Nash: the best response jumps across lambda between two adjacent
    # actions; mark the middle of that bracket.
    ne = np.where(exact, s.lam_nash, (s.bracket_lo + s.bracket_hi) / 2)
    ax.plot(xs, ne, color="white", lw=2.4, zorder=2)
    ax.plot(xs, ne, color="k", lw=0.9, ls="--", zorder=3)
    ax.scatter(xs[exact], ne[exact], s=30, c="white", edgecolors="k", lw=0.9, zorder=5)
    ax.scatter(xs[~exact], ne[~exact], s=30, c="0.6", edgecolors="k", lw=0.9, zorder=5)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(m) for m in ms])
    ax.set_xlim(-0.5, len(ms) - 0.5)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"number of firms $m$")
    ax.set_ylabel(r"shared weight on public ranking $\lambda$")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.06, extend="min" if vals.min() < -lim else "neither")
    cb.set_label(cb_label)
    cb.formatter = plt.FuncFormatter(
        lambda v, _: "0" if abs(v) < 1e-9 else f"{100 * v:+.0f}{unit}".replace("-", MINUS))
    cb.update_ticks()
    ax.set_title(title, loc="left", fontsize=8.5)


def fig_heatmap_exact(sweep, summary):
    w = exact_heatmap_data(sweep)
    r = summary.iloc[0]
    setting = (rf"($k={r.k}$, $\theta_{{\mathrm{{pub}}}}={r.theta_public:g}$, "
               rf"$\theta_{{\mathrm{{priv}}}}={r.theta_private:g}$, $f={r.hire_fraction:g}$)")
    recall = ("recall_gain", "recall gain over public (pp)", "")
    welfare = ("gap_closed", "welfare gap closed vs. public", "%")
    handles = [
        Line2D([0], [0], color="k", marker="*", ms=7, lw=0.8, label=r"best $\lambda$ for this measure"),
        Line2D([0], [0], color="k", ls="--", lw=0.9, marker="o", ms=5, mfc="white",
               label=r"symmetric Nash $\lambda$ (exact)"),
    ]
    if not summary.nash_found.all():
        handles.append(Line2D([0], [0], color="none", marker="o", ms=5, mfc="0.6", mec="k",
                              label="no symmetric Nash: best response jumps across here"))
    for (col, cb_label, unit), title, name in ((recall, "Recall gain", "recovery_heatmap"),
                                               (welfare, "Welfare gap closed", "recovery_heatmap_welfare")):
        fig, ax = plt.subplots(figsize=(3.4, 3.0), layout="constrained")
        draw_exact_heatmap(fig, ax, w, summary, col, cb_label, f"{title} {setting}", unit)
        fig.legend(handles=handles, loc="outside lower center", ncol=1, frameon=False, fontsize=6.5)
        save(fig, name)

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 2.7), layout="constrained")
    draw_exact_heatmap(fig, a, w, summary, recall[0], recall[1], "(a) Recall gain over public", recall[2])
    draw_exact_heatmap(fig, b, w, summary, welfare[0], welfare[1], "(b) Welfare gap closed", welfare[2])
    b.set_ylabel("")
    fig.suptitle(f"Shared weight vs. number of firms {setting}, exact weights", fontsize=8.5)
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=7)
    save(fig, "recovery_heatmaps")


def main():
    fig_heatmap_exact(load(EXP, "sweep.csv"), load(EXP, "summary.csv"))


if __name__ == "__main__":
    main()
