from common import choose_exp, facet_grid, fmt_theta, load, save

EXP = choose_exp("exp2_many_dms")


def sweeps(sweep):
    groups = list(sweep.groupby(["values", "k", "theta_public", "theta_private"]))
    fig, axes = facet_grid(2, len(groups), width=4.2, height=3.2)
    for col, ((values, k, theta_a, theta_p), s) in enumerate(groups):
        for m, t in s.groupby("m"):
            line, = axes[0, col].plot(t.lam, t.efficiency, "-", label=f"m={m}")
            nash = t[t.is_symmetric_nash]
            axes[0, col].scatter(nash.lam, nash.efficiency, marker="o", facecolors="none",
                                 edgecolors=line.get_color(), s=40)
            axes[1, col].plot(t.lam, t.jaccard, "-", c=line.get_color(), label=f"m={m}")
            axes[1, col].axhline(t.jaccard_public_topk.iloc[0], c=line.get_color(), ls="--", lw=0.8)
        axes[0, col].set_title(
            f"{values}, k={k}, public θ={fmt_theta(theta_a)}, private θ={fmt_theta(theta_p)}",
            fontsize=9,
        )
        axes[0, col].set_ylabel("efficiency (W / W_max)")
        axes[1, col].set_ylabel("Jaccard w/ true top-mk")
        axes[1, col].set_xlabel(r"common $\lambda$ (weight on public)")
    axes[0, 0].legend(fontsize=7, title="circles = sym. Nash", title_fontsize=7)
    axes[1, 0].plot([], [], "k--", lw=0.8, label="public top-mk")
    axes[1, 0].legend(fontsize=7)
    save(fig, EXP, "sweeps.png")


def summary_plots(summary):
    groups = list(summary.groupby(["values", "k"]))
    fig, axes = facet_grid(2, len(groups), width=4.2, height=3.2)
    for col, ((values, k), s) in enumerate(groups):
        for (theta_a, theta_p), t in s.groupby(["theta_public", "theta_private"]):
            t = t.sort_values("m")
            label = f"public θ={fmt_theta(theta_a)}, private θ={fmt_theta(theta_p)}"
            line, = axes[0, col].plot(t.m, t.W_opt / t.W_public - 1, "o-", label=label)
            axes[0, col].plot(t.m, t.W_nash_mean / t.W_public - 1, "^--", c=line.get_color(), alpha=0.6)
            axes[1, col].plot(t.m, t.jaccard_max - t.jaccard_public_topk, "o-", c=line.get_color(), label=label)
        axes[0, col].axhline(0, c="k", lw=0.8)
        axes[1, col].axhline(0, c="k", lw=0.8)
        axes[0, col].set_title(f"values={values}, k={k}")
        axes[0, col].set_ylabel("welfare gain over all-public\n(solid: best λ, dashed: sym. Nash)")
        axes[1, col].set_ylabel("best Jaccard − public top-mk")
        axes[1, col].set_xlabel("number of decision makers m")
    axes[0, 0].legend(fontsize=7)
    save(fig, EXP, "summary.png")


def main():
    sweeps(load(EXP, "sweep.csv"))
    summary_plots(load(EXP, "summary.csv"))


if __name__ == "__main__":
    main()
