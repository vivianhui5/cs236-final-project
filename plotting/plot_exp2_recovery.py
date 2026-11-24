"""Paper figures for exp2 (fixed hire fraction): recovery of the true top-ell as firms are added.

Recovery here is recall: the share of the true top ell = m*k candidates that end up
hired, from the per-trial `overlap` column. The public baseline is the lam = 1 row
(all firms follow the public ranking), which hires exactly the public top ell.

Writes three figures to results/exp2_fixed_fraction/figures/:
  recovery_main.*      share of the public ranking's misses fixed, recall, best lambda
  recovery_firms_vs_hires.*   same total hires, more firms vs more hires per firm
  recovery_heatmap.*   recall gain over public for every (m, lambda)

Usage: python plotting/plot_exp2_recovery.py [results_name], default exp2_fixed_fraction.
For exact-action runs (experiments/exp2_exact.py, which writes summary.csv with lam_nash)
only the heatmaps are drawn, from the single (k, theta_private, hire_fraction) in the run.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from common import load
from monoculture import lam_breakpoints
from monoculture.io import REPO_ROOT, RESULTS_DIR

EXP = sys.argv[1] if len(sys.argv) > 1 else "exp2_fixed_fraction"
MAIN_FRACTION = 0.2  # hire fraction shown in the single-config panels
MINUS = "−"

C_PUBLIC, C_BLEND, C_PRIVATE = "#52514e", "#2a78d6", "#1baf7a"
C_THETA = {0.25: "#2a78d6", 0.111: "#6250d6"}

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

KEY = ["theta_private", "k", "hire_fraction", "m"]


def theta_key(t):
    return 0.25 if np.isclose(t, 0.25) else 0.111


def recovery_table(sweep: pd.DataFrame) -> pd.DataFrame:
    """One row per config: recall of public, all-private, and the best shared lambda."""
    w = sweep.copy()
    w["rec"] = w.overlap / (w.m * w.k)
    pub = w[np.isclose(w.lam, 1)].set_index(KEY).rec.rename("rec_public")
    priv = w[np.isclose(w.lam, 0)].set_index(KEY).rec.rename("rec_private")
    best = w.loc[w.groupby(KEY).rec.idxmax()].set_index(KEY)[["rec", "lam"]]
    best.columns = ["rec_best", "lam_best"]
    # Welfare: best shared lambda by W, the all-public W(1), and the ideal W_max
    # (hiring exactly the true top ell), recovered as W / efficiency.
    w_pub = w[np.isclose(w.lam, 1)].set_index(KEY).W.rename("W_public")
    w_opt = w.groupby(KEY).W.max().rename("W_opt")
    w_max = (w.W / w.efficiency).groupby([w[c] for c in KEY]).first().rename("W_max")
    d = pd.concat([pub, priv, best, w_pub, w_opt, w_max], axis=1).reset_index()
    # Share of the welfare that all-public leaves on the table which the best blend wins back.
    # Unlike W/W(1) - 1, this does not change if every skill is shifted by a constant.
    d["gap_closed"] = (d.W_opt - d.W_public) / (d.W_max - d.W_public)
    # Share of the true top-ell that the public ranking misses and the blend recovers.
    d["fixed"] = (d.rec_best - d.rec_public) / (1 - d.rec_public)
    d["ell"] = d.m * d.k
    d["theta"] = d.theta_private.map(theta_key)
    return d


def save(fig, name):
    out = RESULTS_DIR / EXP / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
        print(f"  wrote {(out / f'{name}.{ext}').relative_to(REPO_ROOT)}")
    plt.close(fig)


def pct_axis(ax):
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%".replace("-", MINUS)))


def band_lines(ax, d, col, ms):
    """Mean over hire fractions (line) and their range (band), per private accuracy and k."""
    for theta in (0.25, 0.111):
        for k, ls, mk in ((1, "-", "o"), (3, "--", "s")):
            g = d[(d.theta == theta) & (d.k == k)]
            stats = g.groupby("m")[col].agg(["mean", "min", "max"]).reindex(ms)
            ax.fill_between(ms, stats["min"], stats["max"], color=C_THETA[theta], alpha=0.12, lw=0)
            ax.plot(ms, stats["mean"], color=C_THETA[theta], ls=ls, marker=mk, ms=3.5, lw=1.5,
                    mfc="white" if k == 3 else C_THETA[theta], mew=1.0)


def fig_main(d):
    fig, axs = plt.subplots(2, 2, figsize=(6.75, 4.4), layout="constrained")
    (a, w), (b, c) = axs
    ms = sorted(d.m.unique())

    # (a) share of the public ranking's misses that the best blend recovers.
    band_lines(a, d, "fixed", ms)
    a.axhline(0, color=C_PUBLIC, lw=1.0)
    a.set_ylabel("public's misses recovered")
    a.set_title(r"(a) Recovery: true top-$\ell$ the public ranking misses", loc="left")
    pct_axis(a)

    # (b) same idea for welfare: share of the gap to the ideal hire that is closed.
    band_lines(w, d, "gap_closed", ms)
    w.axhline(0, color=C_PUBLIC, lw=1.0)
    w.set_ylabel("welfare gap closed")
    w.set_title("(b) Welfare: gap to the ideal hire closed", loc="left")
    pct_axis(w)

    # (c) absolute recall at one config, k = 1.
    g = d[(d.theta == 0.25) & (d.k == 1) & np.isclose(d.hire_fraction, MAIN_FRACTION)].sort_values("m")
    b.fill_between(g.m, g.rec_public, g.rec_best, color=C_BLEND, alpha=0.15, lw=0)
    b.plot(g.m, g.rec_best, color=C_BLEND, lw=1.8, marker="o", ms=3.5, label="best shared blend")
    b.plot(g.m, g.rec_public, color=C_PUBLIC, lw=1.4, marker="s", ms=3.2, label=r"public top-$\ell$")
    b.plot(g.m, g.rec_private, color=C_PRIVATE, lw=1.4, ls="-.", label="all-private")
    b.set_ylabel(r"true top-$\ell$ hired (recall)")
    b.set_title(rf"(c) Recall ($k=1$, $\theta_{{\mathrm{{priv}}}}=0.25$, $f={MAIN_FRACTION:g}$)", loc="left")
    b.set_ylim(0, 1)
    pct_axis(b)
    b.legend(loc="lower right", frameon=False, handlelength=2.0)

    # (d) the shared lambda that maximizes recall.
    band_lines(c, d, "lam_best", ms)
    c.set_ylim(0.3, 1.0)
    c.set_ylabel(r"recall-maximizing $\lambda$")
    c.set_title("(d) Weight on public ranking", loc="left")

    for ax in axs.flat:
        ax.set_xlabel(r"number of firms $m$")
        ax.set_xticks(ms)

    handles = [
        Line2D([0], [0], color="0.3", ls="-", marker="o", ms=3.5, label=r"$k=1$ hire per firm"),
        Line2D([0], [0], color="0.3", ls="--", marker="s", ms=3.5, mfc="white", label=r"$k=3$ hires per firm"),
        Line2D([0], [0], color=C_THETA[0.25], lw=2, label=r"$\theta_{\mathrm{priv}}=0.25$"),
        Line2D([0], [0], color=C_THETA[0.111], lw=2, label=r"$\theta_{\mathrm{priv}}=0.11$"),
        plt.Rectangle((0, 0), 1, 1, color="0.3", alpha=0.15, label="range over hire fractions"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=5, frameon=False,
               columnspacing=1.2, handlelength=2.0)
    fig.text(0.5, -0.06,
             r"(a) $(R_{\mathrm{blend}} - R_{\mathrm{public}}) / (1 - R_{\mathrm{public}})$ for recall $R$;  "
             r"(b) $(W(\lambda^{\mathrm{opt}}) - W(\mathbf{1})) / (W_{\max} - W(\mathbf{1}))$."
             "\n"
             rf"$\theta_{{\mathrm{{pub}}}}=0.43$. Lines in (a), (b), (d) average the three hire fractions "
             rf"(band: their range); (c) uses hire fraction {MAIN_FRACTION:g}.",
             ha="center", fontsize=7, color="0.35", linespacing=1.5)
    save(fig, "recovery_main")


def fig_firms_vs_hires(d):
    """Same number of total hires ell, split across more firms (k=1) or fewer (k=3)."""
    fig, ax = plt.subplots(figsize=(3.3, 2.4), layout="constrained")
    for theta in (0.25, 0.111):
        for k, ls, mk in ((1, "-", "o"), (3, "--", "s")):
            g = d[(d.theta == theta) & (d.k == k)]
            stats = g.groupby("ell").fixed.agg(["mean", "min", "max"])
            ax.fill_between(stats.index, stats["min"], stats["max"], color=C_THETA[theta], alpha=0.12, lw=0)
            ax.plot(stats.index, stats["mean"], color=C_THETA[theta], ls=ls, marker=mk, ms=3.5, lw=1.5,
                    mfc="white" if k == 3 else C_THETA[theta], mew=1.0)
    ax.axhline(0, color=C_PUBLIC, lw=1.0)
    ax.set_xscale("log")
    ells = sorted(d.ell.unique())
    ax.set_xticks(ells)
    ax.set_xticklabels([str(e) for e in ells])
    ax.minorticks_off()
    ax.set_xlabel(r"total hires $\ell = m k$")
    ax.set_ylabel("public's misses recovered")
    pct_axis(ax)
    ax.set_title("Same total hires: more firms vs. more hires per firm", loc="left", fontsize=8.5)
    ax.legend(handles=[
        Line2D([0], [0], color="0.3", ls="-", marker="o", ms=3.5, label=r"$k=1$ ($m=\ell$ firms)"),
        Line2D([0], [0], color="0.3", ls="--", marker="s", ms=3.5, mfc="white", label=r"$k=3$ ($m=\ell/3$ firms)"),
        Line2D([0], [0], color=C_THETA[0.25], lw=1.5, label=r"$\theta_{\mathrm{priv}}=0.25$"),
        Line2D([0], [0], color=C_THETA[0.111], lw=1.5, label=r"$\theta_{\mathrm{priv}}=0.11$"),
    ], loc="upper left", frameon=False, fontsize=7)
    save(fig, "recovery_firms_vs_hires")


def heatmap_data(sweep):
    """One config's (lam, m) grid with recall gain and welfare gap closed vs all-public."""
    w = sweep[np.isclose(sweep.theta_private, 0.25) & (sweep.k == 1)
              & np.isclose(sweep.hire_fraction, MAIN_FRACTION)].copy()
    w["rec"] = w.overlap / (w.m * w.k)
    pub = w[np.isclose(w.lam, 1)].set_index("m")
    w["recall_gain"] = w.rec - w.m.map(pub.rec)
    w_max = w.W / w.efficiency
    w["gap_closed"] = (w.W - w.m.map(pub.W)) / (w_max - w.m.map(pub.W))
    return w


def draw_heatmap(fig, ax, w, col, cb_label, title, unit):
    piv = w.pivot(index="lam", columns="m", values=col).sort_index()
    ms, lams = piv.columns.to_numpy(), piv.index.to_numpy()
    vals = piv.to_numpy()
    # Symmetric around 0 so white means "same as all-public". The scale is set by the
    # positive side; anything more negative than -max saturates (colorbar arrow).
    lim = vals.max()
    im = ax.pcolormesh(np.arange(len(ms) + 1) - 0.5, np.append(lams, lams[-1] + 0.05) - 0.025, vals,
                       cmap="RdBu", vmin=-lim, vmax=lim, shading="flat")
    best = piv.idxmax()
    ax.plot(np.arange(len(ms)), best.to_numpy(), color="k", marker="*", ms=7, lw=0.8, zorder=4,
            label=r"best $\lambda$ for this measure")
    # Symmetric equilibrium for each m: a shared lambda where one firm cannot raise its own
    # utility by switching to another grid weight. Where no grid point is exactly an
    # equilibrium, use the lambda with the smallest gain from deviating (open circle).
    ne = equilibrium_by_m(w).reindex(ms)
    xs = np.arange(len(ms))
    ax.plot(xs, ne.lam, color="white", lw=2.4, zorder=2)
    ax.plot(xs, ne.lam, color="k", lw=0.9, ls="--", zorder=3)
    ax.scatter(xs[ne.exact], ne.lam[ne.exact], s=30, c="white", edgecolors="k", lw=0.9, zorder=5)
    ax.scatter(xs[~ne.exact], ne.lam[~ne.exact], s=30, c="0.6", edgecolors="k", lw=0.9, zorder=5)
    ax.set_xticks(np.arange(len(ms)))
    ax.set_xticklabels([str(m) for m in ms])
    ax.set_xlabel(r"number of firms $m$")
    ax.set_ylabel(r"shared weight on public ranking $\lambda$")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.06, extend="min" if vals.min() < -lim else "neither")
    cb.set_label(cb_label)
    cb.formatter = plt.FuncFormatter(
        lambda v, _: "0" if abs(v) < 1e-9 else f"{100 * v:+.0f}{unit}".replace("-", MINUS))
    cb.update_ticks()
    ax.set_title(title, loc="left", fontsize=8.5)


def equilibrium_by_m(w):
    """Per m: the symmetric-Nash lambda (highest welfare if several), else the min-gain lambda."""
    rows = {}
    for m, g in w.groupby("m"):
        exact = g[g.is_symmetric_nash]
        pick = exact.loc[exact.W.idxmax()] if len(exact) else g.loc[g.deviation_gain.idxmin()]
        rows[m] = {"lam": pick.lam, "exact": bool(len(exact))}
    return pd.DataFrame.from_dict(rows, orient="index")


def heatmap_legend(fig):
    handles = [
        Line2D([0], [0], color="k", marker="*", ms=7, lw=0.8, label=r"best $\lambda$ for this measure"),
        Line2D([0], [0], color="k", ls="--", lw=0.9, marker="o", ms=5, mfc="white",
               label=r"symmetric Nash $\lambda$"),
        Line2D([0], [0], color="none", marker="o", ms=5, mfc="0.6", mec="k",
               label="approximate Nash (smallest deviation gain)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=7)


def fig_heatmap(sweep):
    w = heatmap_data(sweep)
    setting = rf"($k=1$, $\theta_{{\mathrm{{priv}}}}=0.25$, $f={MAIN_FRACTION:g}$)"
    recall = ("recall_gain", "recall gain over public (pp)", f"Recall gain {setting}", "")
    welfare = ("gap_closed", "welfare gap closed vs. public", f"Welfare gap closed {setting}", "%")

    for (col, cb_label, title, unit), name in ((recall, "recovery_heatmap"), (welfare, "recovery_heatmap_welfare")):
        fig, ax = plt.subplots(figsize=(3.4, 3.0), layout="constrained")
        draw_heatmap(fig, ax, w, col, cb_label, title, unit)
        fig.legend(handles=[
            Line2D([0], [0], color="k", marker="*", ms=7, lw=0.8, label=r"best $\lambda$"),
            Line2D([0], [0], color="k", ls="--", lw=0.9, marker="o", ms=5, mfc="white", label="symmetric Nash"),
            Line2D([0], [0], color="none", marker="o", ms=5, mfc="0.6", mec="k", label="approx. Nash"),
        ], loc="outside lower center", ncol=3, frameon=False, fontsize=6.5, columnspacing=0.8)
        save(fig, name)

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 2.7), layout="constrained")
    draw_heatmap(fig, a, w, *recall[:2], "(a) Recall gain over public", recall[3])
    draw_heatmap(fig, b, w, *welfare[:2], "(b) Welfare gap closed", welfare[3])
    b.set_ylabel("")
    fig.suptitle(f"Shared weight vs. number of firms {setting}", fontsize=8.5)
    heatmap_legend(fig)
    save(fig, "recovery_heatmaps")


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
        cells = g[~np.isin(g.lam, bp)]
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
    sweep = load(EXP, "sweep.csv")
    if "lam_nash" in load(EXP, "summary.csv").columns:
        fig_heatmap_exact(sweep, load(EXP, "summary.csv"))
        return
    d = recovery_table(sweep)
    fig_main(d)
    fig_firms_vs_hires(d)
    fig_heatmap(sweep)


if __name__ == "__main__":
    main()
