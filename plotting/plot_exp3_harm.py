"""Paper figures for exp3: one inaccurate firm, equal vs firm-specific blending weights.

Each scheme is run on two coupled markets: `with_p` (firm 0 has the noisy private
ranking) and `replaced` (firm 0's private ranking redrawn at the normal accuracy).
Harm from the noisy firm = recall(replaced) - recall(with_p), where recall is the
share of the true top ell = m candidates who are hired (per-trial `overlap` / ell).

Usage: python plotting/plot_exp3_harm.py [results_name], default exp3_heterogeneous.
Writes to results/<results_name>/figures/:
  harm_main.*       (a) recall lost to the noisy firm vs m, per scheme; (b) chosen weights
  harm_incidence.*  change in the noisy firm's and the other firms' hire value
"""

import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from common import load
from monoculture import lam_actions
from monoculture.io import REPO_ROOT, RESULTS_DIR

EXP = sys.argv[1] if len(sys.argv) > 1 else "exp3_heterogeneous"
MINUS = "−"

C_BR = "#eb6834"
C_NOISY = "#e34948"
C_OTHER = "#52514e"
# Equal-weight schemes: light (all-private) to dark (mostly public).
EQUAL_COLORS = {"0": "#a8c8ef", "0.25": "#6fa3e3", "0.5": "#2a78d6", "0.75": "#1a4f91"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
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


def scheme_key(row):
    return "BR" if row.scheme == "accuracy_aware" else f"{float(row.lam):g}"


def paired(results):
    """One row per (m, scheme): metrics in the with_p and replaced markets side by side."""
    r = results.copy()
    r["key"] = r.apply(scheme_key, axis=1)
    r["recall"] = r.overlap / (r.m * r.k)
    wide = r.pivot_table(index=["m", "key"], columns="market",
                         values=["recall", "W", "U_p", "U_others_mean"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()
    wide["harm_recall"] = wide.recall_replaced - wide.recall_with_p
    wide["dU_p"] = wide.U_p_with_p - wide.U_p_replaced
    wide["dU_others"] = wide.U_others_mean_with_p - wide.U_others_mean_replaced
    return wide


def scheme_lines(ax, d, col, keys):
    for key in keys:
        g = d[d.key == key].sort_values("m")
        if key == "BR":
            ax.plot(g.m, g[col], color=C_BR, lw=2.0, marker="D", ms=4, zorder=4)
        else:
            ax.plot(g.m, g[col], color=EQUAL_COLORS[key], lw=1.4, marker="o", ms=3.2, zorder=3)


def br_label(results):
    """Legend text for the best-response scheme: the weight ranges firms actually chose."""
    br = results[(results.scheme == "accuracy_aware") & (results.market == "with_p")]
    lams = [[float(x) for x in s.split(";")] for s in br.lams]
    noisy = [l[0] for l in lams]
    others = [v for l in lams for v in l[1:]]
    return (rf"firm-specific (best response): noisy firm $\lambda$ = {min(noisy):.3g}–{max(noisy):.3g}, "
            rf"others {min(others):.3g}–{max(others):.3g}")


def scheme_handles(keys, br_text="firm-specific (best response)"):
    out = []
    for key in keys:
        if key == "BR":
            out.append(Line2D([0], [0], color=C_BR, lw=2.0, marker="D", ms=4, label=br_text))
        else:
            out.append(Line2D([0], [0], color=EQUAL_COLORS[key], lw=1.4, marker="o", ms=3.2,
                              label=rf"equal $\lambda={key}$"))
    return out


def pp_axis(ax):
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{round(100 * v, 2):g}".replace("-", MINUS)))


def action_text(cfg):
    if "lam_step" in cfg:
        return rf"on the grid $\lambda\in\{{0, {cfg['lam_step']:g}, \ldots, 1\}}$"
    count = len(lam_actions(cfg["n"], ties=not cfg.get("no_ties", False)))
    return f"over all {count} distinct weights (exact action set)"


def fig_main(results, d, cfg):
    fig, (r, a, b) = plt.subplots(1, 3, figsize=(6.75, 2.6), layout="constrained")
    ms = sorted(d.m.unique())
    keys = ["0", "0.25", "0.5", "0.75", "BR"]

    # (a) recall achieved with the noisy firm present, relative to all firms following
    # the public ranking (equal lambda = 1). Harm alone can't show this: lambda = 1
    # has zero harm because nobody uses a private ranking, yet recovers less.
    base = d[d.key == "1"].set_index("m").recall_with_p
    d = d.assign(rec_vs_public=d.recall_with_p - d.m.map(base))
    # Equal lambda = 0 is left out of this panel only: at -24 to -10 pp it would squash the rest.
    shown = [k for k in keys if k != "0"]
    scheme_lines(r, d, "rec_vs_public", shown)
    r.axhline(0, color=C_OTHER, lw=1.0)
    vals = d[d.key.isin(shown)].rec_vs_public
    r.set_ylim(vals.min() - 0.008, vals.max() + 0.012)
    worst = d[d.key == "0"].rec_vs_public
    r.set_ylabel("recall vs. all-public (pp)")
    r.set_title("(a) Recovery with the noisy firm", loc="left")

    # (b) recall lost because firm 0 is noisy, per scheme.
    scheme_lines(a, d, "harm_recall", keys)
    a.axhline(0, color=C_OTHER, lw=1.0)
    a.set_ylabel("recall lost to the noisy firm (pp)")
    a.set_title("(b) Harm from the noisy firm", loc="left")

    for ax in (r, a):
        ax.set_xticks(ms)
        ax.set_xlabel(r"number of firms $m$")
        pp_axis(ax)
    fig.legend(handles=scheme_handles(keys, br_label(results)) + [Line2D([0], [0], color=C_OTHER, lw=1.0,
               label=r"all-public (equal $\lambda=1$)")],
               loc="outside upper center", ncol=3, frameon=False, fontsize=7, columnspacing=1.0,
               handlelength=1.8)

    # (b) weights chosen under best response, with and without the noisy firm.
    br = results[results.scheme == "accuracy_aware"].copy()
    off = {"with_p": -0.17, "replaced": 0.17}
    for row in br.itertuples():
        lams = [float(x) for x in row.lams.split(";")]
        x0 = row.m + off[row.market]
        faded = row.market == "replaced"
        others = np.array(lams[1:])
        # Spread tied weights sideways so every firm is visible.
        jitter = np.zeros(len(others))
        for v in np.unique(others):
            idx = np.flatnonzero(others == v)
            jitter[idx] = (np.arange(len(idx)) - (len(idx) - 1) / 2) * 0.07
        b.scatter(x0 + jitter, others, s=14, color=C_OTHER, alpha=0.35 if faded else 0.85, lw=0, zorder=3)
        b.scatter([x0], [lams[0]], s=34, marker="D", zorder=4,
                  facecolor="white" if faded else C_NOISY, edgecolor=C_NOISY, lw=1.1)
        if not row.converged:
            b.annotate(r"$\dagger$", (x0, max(lams) + 0.03), ha="center", fontsize=8, color="0.3")
    b.set_xticks(ms)
    b.set_ylim(0.3, 1.05)
    b.set_xlabel(r"number of firms $m$")
    b.set_ylabel(r"weight on public $\lambda_j$")
    b.set_title("(c) Best-response weights", loc="left")
    b.legend(handles=[
        Line2D([0], [0], color="none", marker="D", ms=5.5, mfc=C_NOISY, mec=C_NOISY,
               label=rf"noisy firm ($\theta={cfg['theta_noisy'][0]:.2f}$), left column"),
        Line2D([0], [0], color="none", marker="D", ms=5.5, mfc="white", mec=C_NOISY,
               label=rf"same firm replaced ($\theta={cfg['theta_base']:g}$), right"),
        Line2D([0], [0], color="none", marker="o", ms=4, mfc=C_OTHER, mec="none",
               label=rf"other firms ($\theta={cfg['theta_base']:g}$)"),
    ], loc="lower left", frameon=False, fontsize=6.5, handletextpad=0.2, borderaxespad=0.2)

    off_scale = f"{100 * worst.min():.0f} to {100 * worst.max():.0f}".replace("-", MINUS)
    lines = [
        rf"$\theta_{{\mathrm{{pub}}}}={cfg['theta_public']:.2f}$, $n={cfg['n']}$, $k=1$. "
        r"Equal: every firm uses the same $\lambda$. Firm-specific: each firm best-responds "
        + action_text(cfg) + "; per-firm values in (c).",
        r"Harm = recall with the noisy firm's ranking redrawn at normal accuracy minus recall with it "
        rf"(zero for equal $\lambda=1$ by construction). (a) omits equal $\lambda=0$ ({off_scale} pp).",
    ]
    if not br.converged.all():
        lines.append(r"$\dagger$: best-response dynamics did not settle within the round limit.")
    fig.text(0.5, -0.03, "\n".join(lines), ha="center", va="top", fontsize=6.5, color="0.35",
             linespacing=1.5)
    save(fig, "harm_main")


def fig_incidence(results, d, cfg):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 2.5), layout="constrained")
    ms = sorted(d.m.unique())
    keys = ["0", "0.5", "BR"]
    scheme_lines(a, d, "dU_p", keys)
    scheme_lines(b, d, "dU_others", keys)
    for ax, title in ((a, "(a) The noisy firm itself"), (b, "(b) Each other firm (average)")):
        ax.axhline(0, color=C_OTHER, lw=0.8)
        ax.set_xticks(ms)
        ax.set_xlabel(r"number of firms $m$")
        ax.set_title(title, loc="left")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{round(v, 4):+g}".replace("-", MINUS)
                                                       if abs(v) > 1e-9 else "0"))
    a.set_ylabel("change in expected hire value\n(with noisy ranking − replaced)")
    fig.legend(handles=scheme_handles(keys, br_label(results)), loc="outside upper center", ncol=3,
               frameon=False, fontsize=7)
    fig.text(0.5, -0.05, "Hire value is the expected skill of the candidate a firm hires (standard-normal "
             "scale). Note the different y-axis ranges.", ha="center", fontsize=6.8, color="0.35")
    save(fig, "harm_incidence")


def main():
    results = load(EXP, "results.csv")
    cfg = json.loads((RESULTS_DIR / EXP / "config.json").read_text())
    d = paired(results)
    fig_main(results, d, cfg)
    fig_incidence(results, d, cfg)


if __name__ == "__main__":
    main()
