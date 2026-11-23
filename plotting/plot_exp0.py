import matplotlib.pyplot as plt
import numpy as np

from common import choose_exp, facet_grid, load, save

EXP = choose_exp("exp0_replicate_kr")
# sampled from K&R fig 3
COLORS = {"AA": "#d2e4cc", "AH": "#929fd8", "HH": "#ecb2b1", "AA+HH": "#f2d98a", "harm": "#7f7f7f"}


def grid(df, col, th_h, th_a):
    return df.pivot(index="theta_a", columns="theta_h", values=col).loc[th_a, th_h].to_numpy(dtype=float)


def boundary_at(th_h, th_a, margin, x):
    # theta_a where margin first turns nonnegative in the column nearest theta_h = x
    col = margin[:, np.argmin(np.abs(th_h - x))]
    idx = np.flatnonzero(col >= 0)
    return th_a[idx[0]] if len(idx) else th_a[-1]


def main():
    df = load(EXP, "equilibria.csv")
    th_h, th_a = np.sort(df.theta_h.unique()), np.sort(df.theta_a.unique())
    X, Y = np.meshgrid(th_h, th_a)
    d_a = grid(df, "u_AA", th_h, th_a) - grid(df, "u_HA", th_h, th_a)  # >= 0: AA is an equilibrium
    d_h = grid(df, "u_HH", th_h, th_a) - grid(df, "u_AH", th_h, th_a)  # >= 0: HH is an equilibrium
    harm = np.minimum(d_a, grid(df, "W_HH", th_h, th_a) - grid(df, "W_AA", th_h, th_a))
    big = 1e9

    with plt.rc_context({"axes.grid": False, "axes.spines.top": True, "axes.spines.right": True,
                         "hatch.color": "#808080", "hatch.linewidth": 1.0}):
        fig, axes = facet_grid(1, 1, width=6.4, height=4.8)
        ax = axes[0, 0]
        ax.set_facecolor(COLORS["AA"])
        ax.contourf(X, Y, d_h, levels=[0, big], colors=[COLORS["HH"]])
        ax.contourf(X, Y, np.maximum(d_a, d_h), levels=[-big, 0], colors=[COLORS["AH"]])
        if (np.minimum(d_a, d_h) > 0).any():
            ax.contourf(X, Y, np.minimum(d_a, d_h), levels=[0, big], colors=[COLORS["AA+HH"]])
        if (harm > 0).any():
            ax.contourf(X, Y, harm, levels=[0, big], colors=[COLORS["harm"]], alpha=0.15)
            ax.contourf(X, Y, harm, levels=[0, big], colors="none", hatches=["\\"])
        ax.contour(X, Y, d_a, levels=[0], colors="k", linestyles="--", linewidths=1.5)
        ax.contour(X, Y, d_h, levels=[0], colors="k", linestyles="--", linewidths=1.5)

        lo, hi = th_h[0], th_h[-1]
        span = hi - lo
        ax.text(lo + 0.25 * span, lo + 0.625 * span, "$AA$", ha="center", va="center", fontsize=12)
        ax.text(lo + 0.625 * span, lo + 0.25 * span, "$HH$", ha="center", va="center", fontsize=12)
        x_ah = lo + 0.76 * span
        a_star = boundary_at(th_h, th_a, d_a, x_ah)
        if a_star > x_ah:
            ax.text(x_ah, (x_ah + a_star) / 2 + 0.005 * span, "$AH$", ha="center", va="center", fontsize=12)
        x_star = lo + 0.61 * span
        ax.text(x_star, boundary_at(th_h, th_a, d_a, x_star) - 0.03 * span, "$A*$",
                ha="center", va="center", fontsize=12)
        ax.text(x_star + 0.05 * span, x_star + 0.0175 * span, "$H*$",
                ha="center", va="center", fontsize=12)

        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ticks = [t for t in ax.get_xticks() if lo < t <= hi]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlabel(r"$\theta_H$")
        ax.set_ylabel(r"$\theta_A$")
        save(fig, EXP, "equilibrium_regions.png")


if __name__ == "__main__":
    main()
