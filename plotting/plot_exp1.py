"""Plot Experiment 1: two decision makers sweeping (lam1, lam2)."""

import numpy as np

from common import facet_grid, load, save
from monoculture.analysis import best_response_curves

EXP = "exp1_two_dms"


def heatmaps(grid):
    for (values, k, phi_a), sub in grid.groupby(["values", "k", "phi_public"]):
        phis = sorted(sub.phi_private.unique())
        fig, axes = facet_grid(2, len(phis), width=3.6, height=3.4)
        for col, phi_p in enumerate(phis):
            g = sub[sub.phi_private == phi_p]
            lams = np.sort(g.lam1.unique())
            br1, br2 = best_response_curves(g)
            opt = g.loc[g.W.idxmax()]
            nash = g[g.is_nash]
            for row, metric in enumerate(["W", "jaccard"]):
                ax = axes[row, col]
                z = g.pivot(index="lam2", columns="lam1", values=metric).loc[lams, lams].to_numpy()
                im = ax.imshow(z, origin="lower", extent=[0, 1, 0, 1], cmap="viridis", aspect="equal")
                fig.colorbar(im, ax=ax, fraction=0.046)
                ax.plot(br1.lam1, br1.lam2, "w-", lw=1.2, label="BR of DM1")
                ax.plot(br2.lam1, br2.lam2, "w--", lw=1.2, label="BR of DM2")
                ax.scatter(nash.lam1, nash.lam2, marker="o", s=40, facecolors="none", edgecolors="red", label="Nash")
                ax.scatter([opt.lam1], [opt.lam2], marker="*", s=120, c="orange", label="max W")
                ax.grid(False)
                ax.set_title(f"{metric}, $\\phi_{{priv}}$={phi_p:g}")
                ax.set_xlabel(r"$\lambda_1$ (weight on public)")
                ax.set_ylabel(r"$\lambda_2$")
        axes[0, 0].legend(fontsize=7, loc="lower left")
        fig.suptitle(f"m=2, k={k}, values={values}, $\\phi_{{public}}$={phi_a:g}")
        save(fig, EXP, f"heatmaps_{values}_k{k}_pub{phi_a:g}.png")


def summary_plots(summary):
    groups = list(summary.groupby(["values", "k"]))
    fig, axes = facet_grid(3, len(groups), width=4.2, height=3.2)
    for col, ((values, k), s) in enumerate(groups):
        for phi_a, t in s.groupby("phi_public"):
            t = t.sort_values("phi_private")
            ax = axes[0, col]
            line, = ax.plot(t.phi_private, t.W_opt / t.W_public, "o-", label=f"max W, pub={phi_a:g}")
            ax.plot(t.phi_private, t.W_private / t.W_public, "s:", c=line.get_color(), label=f"all private, pub={phi_a:g}")
            ax.plot(t.phi_private, t.W_nash_mean / t.W_public, "^--", c=line.get_color(), alpha=0.6,
                    label=f"Nash (mean), pub={phi_a:g}")
            ax = axes[1, col]
            ax.plot(t.phi_private, t.lam_sym_opt, "o-", c=line.get_color(), label=f"sym. optimum, pub={phi_a:g}")
            ax = axes[2, col]
            ax.plot(t.phi_private, t.jaccard_max, "o-", c=line.get_color(), label=f"best blend, pub={phi_a:g}")
            ax.plot(t.phi_private, t.jaccard_public_topk, "--", c=line.get_color(), alpha=0.6)
        axes[0, col].axhline(1, c="k", lw=0.8)
        axes[0, col].set_title(f"values={values}, k={k}")
        axes[0, col].set_ylabel("welfare / W(all public)")
        axes[1, col].set_ylabel(r"welfare-optimal symmetric $\lambda$")
        axes[1, col].set_ylim(-0.05, 1.05)
        axes[2, col].set_ylabel("Jaccard w/ true top-mk")
        axes[2, col].set_xlabel(r"$\phi_{private}$ (higher = noisier)")
    for ax in axes[:, 0]:
        ax.legend(fontsize=7)
    axes[2, 0].plot([], [], "k--", alpha=0.6, label="public top-mk (same color)")
    axes[2, 0].legend(fontsize=7)
    save(fig, EXP, "summary.png")


def main():
    heatmaps(load(EXP, "grid.csv"))
    summary_plots(load(EXP, "summary.csv"))


if __name__ == "__main__":
    main()
