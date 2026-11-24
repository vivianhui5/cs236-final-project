"""Paper Figure 1: welfare and weights of the four symmetric strategies vs private accuracy.

Usage: plot_fig1_welfare.py [results_name]

For an exact-action run (experiments/exp1_exact.py, grid has lam1_tie), each weight is drawn
with a band over its plateau: the neighboring actions whose outcomes are identical in every
trial. The weight-difference strip is then the gap between the two plateaus, 0 if they overlap.
"""

import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from common import load
from monoculture import lam_cell
from monoculture.io import REPO_ROOT, RESULTS_DIR

EXP = sys.argv[1] if len(sys.argv) > 1 else "exp1_video_shared"
# Panel (a) has a broken y-axis: a linear main axis down to BREAK (%), and a short
# lower axis on its own linear scale for the all-private curve below that.
BREAK = -4.0

COLORS = {"opt": "#2a78d6", "nash": "#eb6834", "public": "#52514e", "private": "#1baf7a"}
STYLE = {
    "opt": dict(color=COLORS["opt"], lw=1.8, ls="-", marker="o", ms=3.2, label=r"welfare-optimal $\lambda^{\mathrm{opt}}$"),
    "nash": dict(color=COLORS["nash"], lw=1.6, ls="--", marker="D", ms=3.2, mfc="white", mew=1.0,
                 label=r"symmetric Nash $\lambda^{\mathrm{NE}}$"),
    "public": dict(color=COLORS["public"], lw=1.4, ls="-", label=r"all-public ($\lambda = 1$)"),
    "private": dict(color=COLORS["private"], lw=1.6, ls="-.", label=r"all-private ($\lambda = 0$)"),
}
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


def line_kw(key):
    return {k: v for k, v in STYLE[key].items() if k != "label"}


def plateau(lams, keys, i, n):
    # Widest run of neighbors of action i with identical outcome keys, as a lambda range.
    lo = hi = i
    while lo > 0 and all(k[lo - 1] == k[i] for k in keys):
        lo -= 1
    while hi < len(lams) - 1 and all(k[hi + 1] == k[i] for k in keys):
        hi += 1
    return lam_cell(n, lams[lo])[0], lam_cell(n, lams[hi])[1]


def symmetric_points(g: pd.DataFrame, n=None) -> dict:
    """Symmetric optimum and symmetric Nash of the seat-averaged game on one theta's grid."""
    lams = np.sort(g.lam1.unique())
    U1 = g.pivot(index="lam1", columns="lam2", values="U1").loc[lams, lams].to_numpy()
    U2 = g.pivot(index="lam1", columns="lam2", values="U2").loc[lams, lams].to_numpy()
    W = g.pivot(index="lam1", columns="lam2", values="W").loc[lams, lams].to_numpy()
    # u[a, b]: utility of playing a against b, averaged over the two seats.
    u = (U1 + U2.T) / 2
    w_diag = np.diag(W)
    i_opt = int(np.argmax(w_diag))
    # Gain from the best unilateral deviation away from the symmetric profile (b, b).
    gain = u.max(axis=0) - np.diag(u)
    nash = np.flatnonzero(gain <= 1e-12)
    if nash.size == 0:
        nash = np.array([int(np.argmin(gain))])
    i_ne = int(nash[np.argmax(w_diag[nash])])
    extra = {}
    if n is not None:
        keys = [np.diag(U1), np.diag(U2)]
        extra = dict(zip(["opt_lo", "opt_hi"], plateau(lams, keys, i_opt, n)))
        extra.update(zip(["ne_lo", "ne_hi"], plateau(lams, keys, i_ne, n)))
    return dict(**extra,
        lam_opt=lams[i_opt], W_opt=w_diag[i_opt],
        lam_ne=lams[i_ne], W_ne=w_diag[i_ne], exact_ne=bool(gain[i_ne] <= 1e-12),
        W_public=W[-1, -1], W_private=W[0, 0],
        W_se=float(g.loc[(g.lam1 == 1) & (g.lam2 == 1), "W_se"].iloc[0]),
    )


def break_marks(top, bottom, size=0.012):
    """Diagonal slashes on the left spine where the y-axis is broken."""
    kw = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=7, linestyle="none",
              color="k", mec="k", mew=0.8, clip_on=False)
    top.plot([0], [0], transform=top.transAxes, **kw)
    bottom.plot([0], [1], transform=bottom.transAxes, **kw)


def main():
    grid = load(EXP, "grid.csv")
    cfg = json.loads((RESULTS_DIR / EXP / "config.json").read_text())
    exact = "lam1_tie" in grid.columns
    n = cfg["n"] if exact else None
    rows = [dict(theta=th, **symmetric_points(g, n)) for th, g in grid.groupby("theta_private")]
    df = pd.DataFrame(rows).sort_values("theta")
    # All-private comes from summary.csv: a run with --lam-min > 0 has no (0, 0) cell in grid.csv.
    summary = load(EXP, "summary.csv")
    df["W_private"] = np.interp(df.theta, summary.theta_private, summary.W_private)
    lam_step = float(np.diff(np.sort(grid.lam1.unique())).min())
    if not df.exact_ne.all():
        print(f"  note: no exact symmetric Nash at theta = {df.theta[~df.exact_ne].round(3).tolist()}; "
              "used the smallest-gain profile")
    x = df.theta.to_numpy()
    pct = lambda w: 100 * (w / df.W_public.to_numpy() - 1)
    every = max(1, len(x) // 20)

    fig, axes = plt.subplot_mosaic(
        [["A", "B"], ["L", "B"], ["G", "D"]], figsize=(6.75, 3.5), layout="constrained",
        gridspec_kw={"height_ratios": [2.4, 0.8, 1.15]},
    )
    axA, axL, axB, axG, axD = axes["A"], axes["L"], axes["B"], axes["G"], axes["D"]
    fig.get_layout_engine().set(h_pad=0.02, hspace=0.0)
    axA.sharex(axG)
    axL.sharex(axG)
    axB.sharex(axD)

    # Panel A: welfare relative to all-public.
    y_opt, y_ne, y_priv = pct(df.W_opt), pct(df.W_ne), pct(df.W_private)
    hi = float(np.ceil(max(y_opt.max(), y_ne.max(), y_priv.max()))) + 0.5
    lo = float(np.floor(y_priv.min() / 10) * 10)
    beats_both = df.W_opt.to_numpy() > np.maximum(df.W_public, df.W_private).to_numpy() + 1e-12
    first = x[np.argmax(beats_both)]
    for ax in (axA, axL):
        ax.axvspan(first, x[-1], color=COLORS["opt"], alpha=0.06, lw=0, zorder=0)
        ax.plot(x, y_priv, **line_kw("private"), zorder=2)
    # The other three curves never drop below BREAK, so they live on the upper axis only.
    axA.axhline(0, **line_kw("public"), zorder=2)
    axA.plot(x, y_ne, **line_kw("nash"), zorder=3, markevery=every)
    axA.plot(x, y_opt, **line_kw("opt"), zorder=4, markevery=every)
    axA.text(first + 0.015, hi * 0.97, "shaded: blend beats\nboth corners (H1)", fontsize=7.5,
             color=COLORS["opt"], ha="left", va="top")
    # Upper axis: linear from BREAK to the top. Lower axis: linear, coarser, below BREAK.
    axA.set_ylim(BREAK, hi)
    axL.set_ylim(lo, BREAK)
    step = 1 if hi <= 4 else 2
    axA.set_yticks(np.arange(-step * np.floor(-BREAK / step), hi, step))
    low_step = 20 if lo <= -40 else 10
    axL.set_yticks(np.arange(-low_step, lo - 1, -low_step))
    for ax in (axA, axL):
        ax.set_yticklabels([f"{t:g}".replace("-", MINUS) for t in ax.get_yticks()])
    axA.spines["bottom"].set_visible(False)
    axA.tick_params(bottom=False, labelbottom=False)
    axL.spines["top"].set_visible(False)
    axL.tick_params(labelbottom=False)
    break_marks(axA, axL)
    axA.set_ylabel(r"welfare vs. all-public, $W/W(\mathbf{1}) - 1$ (%)")
    axA.yaxis.set_label_coords(-0.11, 0.33)
    axA.set_title(r"(a) Social welfare", loc="left")

    # Panel B: the weights themselves.
    axB.axhline(1, **line_kw("public"), zorder=2)
    axB.axhline(0, **line_kw("private"), zorder=2)
    if exact:
        for key, color in (("ne", COLORS["nash"]), ("opt", COLORS["opt"])):
            axB.fill_between(x, df[f"{key}_lo"], df[f"{key}_hi"], color=color, alpha=0.18, lw=0,
                             step="mid", zorder=1)
        axB.text(x[0] + 0.015 * (x[-1] - x[0]), 0.06, "bands: weights with identical outcomes", fontsize=6.5,
                 color="0.35", ha="left", va="bottom")
    axB.plot(x, df.lam_ne, **line_kw("nash"), zorder=3, markevery=every)
    axB.plot(x, df.lam_opt, **line_kw("opt"), zorder=4, markevery=every)
    axB.set_ylim(-0.06, 1.06)
    axB.set_ylabel(r"weight on public ranking, $\lambda$")
    axB.set_title(r"(b) Symmetric blending weight", loc="left")
    axB.text(x[-1], 0.80, "Nash over-weights\nthe public ranking", fontsize=7, color=COLORS["nash"],
             ha="right", va="center")

    # Strip under (a): the Nash shortfall, as a difference in percentage points.
    gap = pct(df.W_opt) - pct(df.W_ne)
    se = 100 * df.W_se.to_numpy() / df.W_public.to_numpy()
    axG.fill_between(x, 0, se, color="0.85", lw=0, zorder=0, step="mid")
    # Label in the empty top-left corner (the shortfall is small at low accuracy).
    axG.text(0.01, 0.97, r"grey band: 1 s.e. of $W$", transform=axG.transAxes, fontsize=6.5,
             color="0.35", ha="left", va="top")
    axG.axhline(0, color=COLORS["public"], lw=0.6, zorder=1)
    axG.plot(x, gap, color="#0b0b0b", lw=1.2, drawstyle="steps-mid", zorder=3)
    axG.set_ylim(-0.03, max(gap.max(), se.max()) * 1.25)
    axG.set_ylabel("difference\n(pp)")
    axG.set_title(r"Nash shortfall (difference): $W(\lambda^{\mathrm{opt}}) - W(\lambda^{\mathrm{NE}})$,"
                  r" % of $W(\mathbf{1})$", loc="left", fontsize=8)
    axA.tick_params(labelbottom=False)

    # Strip under (b): how far the Nash weight sits from the optimal weight.
    axD.axhline(0, color=COLORS["public"], lw=0.6, zorder=1)
    if exact:
        # Gap between the two plateaus: 0 when they overlap, else the distance between edges.
        above = np.maximum(df.ne_lo - df.opt_hi, 0)
        below = np.minimum(df.ne_hi - df.opt_lo, 0)
        dlam = (above + below).to_numpy()
    else:
        dlam = (df.lam_ne - df.lam_opt).to_numpy()
        for sgn in (1, -1):
            axD.axhline(sgn * lam_step, color="0.6", lw=0.6, ls=":", zorder=1)
        # Label in the half of the strip the curve uses less, away from the lines.
        side = -1 if (dlam > 0).sum() >= (dlam < 0).sum() else 1
        axD.text(0.99, 0.04 if side < 0 else 0.96, f"dotted: ± one grid step ({lam_step:g})",
                 transform=axD.transAxes, fontsize=6.5, color="0.4",
                 ha="right", va="bottom" if side < 0 else "top")
    axD.plot(x, dlam, color="#0b0b0b", lw=1.2, drawstyle="steps-mid", zorder=3)
    span = max(abs(dlam).max(), 0.02 if exact else lam_step) * 1.35
    axD.set_ylim(-span, span)
    axD.set_ylabel("difference\n" + r"($\lambda$)")
    if exact:
        axD.set_title(r"Weight gap between the $\lambda^{\mathrm{NE}}$ and $\lambda^{\mathrm{opt}}$ bands"
                      r"  ($>0$: Nash leans public)", loc="left", fontsize=8)
    else:
        axD.set_title(r"Weight difference: $\lambda^{\mathrm{NE}} - \lambda^{\mathrm{opt}}$"
                      r"  ($>0$: Nash leans public)", loc="left", fontsize=8)
    axB.tick_params(labelbottom=False)

    xlabel = rf"private accuracy $\theta_{{\mathrm{{priv}}}}$  ($\theta_{{\mathrm{{pub}}}} = {cfg['theta_public']:g}$)"
    for ax in (axG, axD):
        ax.set_xlim(x[0], x[-1])
        ax.set_xlabel(xlabel)

    handles = [Line2D([0], [0], **STYLE[k]) for k in ("opt", "nash", "public", "private")]
    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False,
               handlelength=2.4, columnspacing=1.4)

    out = RESULTS_DIR / EXP / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        name = f"fig1_welfare.{ext}"
        fig.savefig(out / name)
        print(f"  wrote {(out / name).relative_to(REPO_ROOT)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
