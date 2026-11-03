"""Fixed hired-fraction matrices: rows are fractions, columns are market settings."""

from common import facet_grid, fmt_theta, load, save

EXP = "exp2_fixed_fraction"
SETTINGS = ["values", "k", "theta_public", "theta_private"]


def matrix(data, metric, ylabel, filename, summary=False):
    fractions = sorted(data.hire_fraction.unique())
    groups = list(data.groupby(SETTINGS))
    ms = sorted(data.m.unique())
    colors = {m: f"C{i % 10}" for i, m in enumerate(ms)}
    fig, axes = facet_grid(len(fractions), len(groups), width=4.1, height=3.0,
                          sharex=True, sharey=True)
    for col, ((values, k, pub, priv), group) in enumerate(groups):
        for row, fraction in enumerate(fractions):
            ax = axes[row, col]
            subset = group[group.hire_fraction == fraction]
            if summary:
                subset = subset.sort_values("m")
                if metric == "efficiency":
                    ax.plot(subset.m, subset.W_opt / subset.W_public - 1,
                            "o-", color="C0", label="Best shared λ")
                    ax.plot(subset.m, subset.W_nash_mean / subset.W_public - 1,
                            "^--", color="C1", label="Symmetric Nash")
                else:
                    ax.plot(subset.m, subset.jaccard_max - subset.jaccard_public_topk,
                            "o-", color="C0", label="Best Jaccard")
                ax.axhline(0, color="black", linewidth=0.8)
                ax.set_xticks(ms)
            else:
                for m, curve in subset.groupby("m"):
                    curve = curve.sort_values("lam")
                    color = colors[m]
                    ax.plot(curve.lam, curve[metric], color=color,
                            label=f"m={m}, n={int(curve.n.iloc[0])}")
                    if metric == "efficiency":
                        nash = curve[curve.is_symmetric_nash]
                        ax.scatter(nash.lam, nash.efficiency, facecolors="none",
                                   edgecolors=color, s=35)
                    else:
                        ax.axhline(curve.jaccard_public_topk.iloc[0],
                                   color=color, linestyle="--", linewidth=0.8)
                ax.set_xlim(0, 1)
            if row == 0:
                ax.set_title(
                    f"{values}, k={k}, public θ={fmt_theta(pub)}, private θ={fmt_theta(priv)}",
                    fontsize=9,
                )
            if col == 0:
                ax.set_ylabel(f"{fraction:.0%} hired\n{ylabel}")
            if row == len(fractions) - 1:
                ax.set_xlabel("Number of firms m" if summary else "Common λ (weight on public)")
            ax.legend(fontsize=6.5, loc="best")
    title = "Fixed hired fraction: n = m × k / fraction"
    if not summary:
        title += ("\nHollow circles: symmetric Nash" if metric == "efficiency" else
                  "\nDashed lines: public top-mk baseline (matching color)")
    fig.suptitle(title, fontsize=12)
    save(fig, EXP, filename)


def main():
    sweep = load(EXP, "sweep.csv")
    summary = load(EXP, "summary.csv")
    matrix(sweep, "efficiency", "Efficiency (W / W_max)", "efficiency_sweeps.png")
    matrix(sweep, "jaccard", "Jaccard with true top-mk", "jaccard_sweeps.png")
    matrix(summary, "efficiency", "Relative welfare gain over public",
           "welfare_summary.png", summary=True)
    matrix(summary, "jaccard", "Best Jaccard − public Jaccard",
           "jaccard_summary.png", summary=True)


if __name__ == "__main__":
    main()
