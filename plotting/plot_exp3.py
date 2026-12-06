"""Figure for experiments/exp3.py: what one noisy decision maker costs, by weighting scheme.

Usage: python plotting/plot_exp3.py [results_name], default exp3.
(a) Recall with the noisy decision maker present, relative to all-public (equal lambda = 1).
(b) Recall lost to the noisy decision maker: recall with decision maker 0's ranking redrawn at
    normal accuracy minus recall with it. Zero for all-public, where no decision maker uses its
    private ranking.
The weights decision makers choose under best response are in deltas.csv (lam_p_*, lam_others_*).
"""

import json
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from style import SERIES, equal_lam_colors, line_kw, load, results_path, save, setting, theta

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


def mark_unsettled(ax, d, col, br, markets, above):
    # "ε" above the best-response point where the dynamics settled only as an epsilon-Nash
    # ("†" where they did not settle) in any of the markets that point uses.
    for m, g in br[br.market.isin(markets)].groupby("m"):
        kinds = set(g.nash_kind)
        if kinds != {"exact"}:
            y = d[(d.key == "BR") & (d.m == m)][col].iloc[0]
            ax.annotate("†" if "none" in kinds else "ε", (m, y), xytext=(0, 7 if above else -13),
                        textcoords="offset points", ha="center", fontsize=9,
                        color=SERIES["best_response"]["color"])


def main():
    results = load(EXP, "results.csv")
    cfg = json.loads(results_path(EXP, "config.json").read_text())
    d = paired(results)
    br = results[results.scheme == "best_response"]
    ms = sorted(d.m.unique())
    equal = [k for k in ("0", "0.25", "0.5", "0.75") if (d.key == k).any()]
    colors = equal_lam_colors(equal)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 3.2), layout="constrained")

    # (a) Does a scheme beat all-public with the noisy decision maker present? Equal lambda = 0 is far
    # below the rest, so it is left out of this panel.
    shown = [k for k in equal if k != "0"] + ["BR"]
    scheme_lines(a, d, "vs_public", shown, colors)
    a.axhline(0, **line_kw("public", lw=1.0))
    a.set(ylabel="recall vs. all-public (pp)", title="(a) Recall with the noisy decision maker")
    mark_unsettled(a, d, "vs_public", br, ["with_p"], above=True)
    lo, hi = a.get_ylim()
    a.set_ylim(lo, hi + 0.08 * (hi - lo))  # room for the ε above the top line
    # (b) How much the noisy decision maker costs.
    scheme_lines(b, d, "harm", equal + ["BR"], colors)
    b.axhline(0, **line_kw("public", lw=1.0))
    b.set(ylabel="recall lost (pp)", title="(b) Recall lost to the noisy decision maker")
    mark_unsettled(b, d, "harm", br, ["with_p", "replaced"], above=False)
    for ax in (a, b):
        percent_points(ax)
        ax.set_xticks(ms)
        ax.set_xlabel(r"number of decision makers $m$")
        ax.title.set_ha("left")
        ax.title.set_x(0)

    handles = [Line2D([0], [0], color=colors[k], lw=1.4, marker="o", ms=3.2,
                      label=rf"equal $\lambda = {k}$") for k in equal]
    handles += [Line2D([0], [0], **line_kw("best_response", lw=2.0, ms=5),
                       label=SERIES["best_response"]["label"]),
                Line2D([0], [0], **line_kw("public", lw=1.0), label=SERIES["public"]["label"])]
    kinds = set(br.nash_kind)
    if "epsilon" in kinds:
        handles.append(Line2D([0], [0], color="none", marker="$ε$", ms=6, mfc="0.3", mec="0.3",
                              label="best response settled only as an ε-Nash"))
    if "none" in kinds:
        handles.append(Line2D([0], [0], color="none", marker="$†$", ms=6, mfc="0.3", mec="0.3",
                              label="best response did not settle"))
    fig.legend(handles=handles, loc="outside lower center", ncol=4)
    text = setting(n=cfg["n"], k=cfg["k"], theta_pub=cfg["theta_public"])
    priv = (f"noisy decision maker {theta('priv', cfg['theta_noisy'][0])}, "
            f"others {theta('priv', cfg['theta_base'])}")
    fig.suptitle(f"One noisy decision maker {text[:-1]}; {priv})")
    save(fig, EXP, "harm")


if __name__ == "__main__":
    main()
