"""Figure for experiments/exp3.py: what one noisy firm costs, by weighting scheme.

Usage: python plotting/plot_exp3.py [results_name], default exp3.
(a) Recall with the noisy firm present, relative to all-public (equal lambda = 1).
(b) Recall lost to the noisy firm: recall with firm 0's ranking redrawn at normal accuracy
    minus recall with it. Zero for all-public, where no firm uses its private ranking.
(c) The weights firms choose under best response, with and without the noisy firm.
"""

import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from style import (LAM_LABEL, SERIES, equal_lam_colors, line_kw, load, results_path, save,
                   setting, theta)

EXP = sys.argv[1] if len(sys.argv) > 1 else "exp3"


def scheme_key(row):
    return "BR" if row.scheme == "best_response" else f"{float(row.lam):g}"


def paired(results):
    # One row per (m, scheme): the with_p and replaced markets side by side.
    r = results.assign(key=results.apply(scheme_key, axis=1))
    wide = r.pivot_table(index=["m", "key"], columns="market", values=["recall"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()
    wide["harm"] = wide.recall_replaced - wide.recall_with_p
    base = wide[wide.key == "1"].set_index("m").recall_with_p
    wide["vs_public"] = wide.recall_with_p - wide.m.map(base)
    return wide


def scheme_lines(ax, d, col, keys, colors):
    for key in keys:
        g = d[d.key == key].sort_values("m")
        if key == "BR":
            ax.plot(g.m, g[col], **line_kw("best_response", lw=2.0, ms=5), zorder=4)
        else:
            ax.plot(g.m, g[col], color=colors[key], lw=1.4, marker="o", ms=3.2, zorder=3)


def percent_points(ax):
    ax.yaxis.set_major_formatter(plt.FuncFormatter(
        lambda v, _: f"{round(100 * v, 2):g}".replace("-", "−")))


def main():
    results = load(EXP, "results.csv")
    cfg = json.loads(results_path(EXP, "config.json").read_text())
    d = paired(results)
    ms = sorted(d.m.unique())
    equal = [k for k in ("0", "0.25", "0.5", "0.75") if (d.key == k).any()]
    colors = equal_lam_colors(equal)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 3.3), layout="constrained")

    # (a) Equal lambda = 0 is far below the rest (about -20 to -45 pp), so it is left out here.
    shown = [k for k in equal if k != "0"] + ["BR"]
    scheme_lines(a, d, "vs_public", shown, colors)
    a.axhline(0, **line_kw("public", lw=1.0))
    a.set(ylabel="recall vs. all-public (pp)", title="(a) Recall")
    # (b) The cost of the noisy firm.
    scheme_lines(b, d, "harm", equal + ["BR"], colors)
    b.axhline(0, **line_kw("public", lw=1.0))
    b.set(ylabel="recall lost (pp)", title="(b) Recall lost to the noisy firm")
    for ax in (a, b):
        percent_points(ax)

    # (c) Best-response weights: the noisy firm (diamond) and the others (dots), with the noisy
    # firm's ranking (left of each m) and with it replaced (right).
    br = results[results.scheme == "best_response"]
    noisy, others = SERIES["noisy"]["color"], SERIES["others"]["color"]
    for row in br.itertuples():
        lams = np.array([float(x) for x in row.lams.split(";")])
        x0 = row.m + (-0.17 if row.market == "with_p" else 0.17)
        rest = lams[1:]
        jitter = np.zeros(len(rest))  # spread tied weights sideways so every firm is visible
        for v in np.unique(rest):
            idx = np.flatnonzero(rest == v)
            jitter[idx] = (np.arange(len(idx)) - (len(idx) - 1) / 2) * 0.07
        c.scatter(x0 + jitter, rest, s=14, color=others, lw=0, zorder=3)
        c.scatter([x0], [lams[0]], s=34, marker="D", lw=1.1, edgecolor=noisy, zorder=4,
                  facecolor=noisy if row.market == "with_p" else "white")
        if row.nash_kind != "exact":
            c.annotate("ε" if row.nash_kind == "epsilon" else "†", (x0, lams.max() + 0.03),
                       ha="center", fontsize=8, color="0.3")
    c.set(ylim=(0.3, 1.05), ylabel=LAM_LABEL, title="(c) Best-response weights")
    for ax in (a, b, c):
        ax.set_xticks(ms)
        ax.set_xlabel(r"number of firms $m$")
        ax.title.set_ha("left")
        ax.title.set_x(0)

    th_n, th_b = cfg["theta_noisy"][0], cfg["theta_base"]
    handles = [Line2D([0], [0], color=colors[k], lw=1.4, marker="o", ms=3.2,
                      label=rf"equal $\lambda = {k}$") for k in equal]
    handles += [Line2D([0], [0], **line_kw("best_response", lw=2.0, ms=5),
                       label=SERIES["best_response"]["label"]),
                Line2D([0], [0], **line_kw("public", lw=1.0), label=SERIES["public"]["label"]),
                Line2D([0], [0], color="none", marker="D", ms=5.5, mfc=noisy, mec=noisy,
                       label=f"noisy firm {theta('priv', th_n)}"),
                Line2D([0], [0], color="none", marker="D", ms=5.5, mfc="white", mec=noisy,
                       label=f"noisy firm replaced {theta('priv', th_b)}"),
                Line2D([0], [0], color="none", marker="o", ms=4, mfc=others, mec="none",
                       label=f"other firms {theta('priv', th_b)}")]
    kinds = set(br.nash_kind)
    if "epsilon" in kinds:
        handles.append(Line2D([0], [0], color="none", marker="$ε$", ms=6, mfc="0.3", mec="0.3",
                              label="dynamics settled only as an ε-Nash"))
    if "none" in kinds:
        handles.append(Line2D([0], [0], color="none", marker="$†$", ms=6, mfc="0.3", mec="0.3",
                              label="dynamics did not settle"))
    fig.legend(handles=handles, loc="outside lower center", ncol=4)
    fig.suptitle(f"One noisy firm {setting(n=cfg['n'], k=cfg['k'], theta_pub=cfg['theta_public'])}")
    save(fig, EXP, "harm")


if __name__ == "__main__":
    main()
