"""Plot Experiment 0: equilibrium regions in the (theta_H, theta_A) plane (K&R Fig. 3)."""

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from common import facet_grid, load, save

EXP = "exp0_replicate_kr"
REGIONS = ["HH", "AH", "AA", "AA+HH"]
COLORS = ["#e8a0a0", "#7f8fe0", "#c7e3b8", "#f2d98a"]


def main():
    df = load(EXP, "equilibria.csv")
    th_h, th_a = np.sort(df.theta_h.unique()), np.sort(df.theta_a.unique())
    piv = df.pivot(index="theta_a", columns="theta_h", values="region").loc[th_a, th_h]
    harm = df.pivot(index="theta_a", columns="theta_h", values="monoculture_harm").loc[th_a, th_h]
    codes = piv.replace({r: i for i, r in enumerate(REGIONS)}).to_numpy(dtype=float)

    fig, axes = facet_grid(1, 1, width=5.5, height=5)
    ax = axes[0, 0]
    extent = [th_h[0], th_h[-1], th_a[0], th_a[-1]]
    ax.imshow(codes, origin="lower", extent=extent, aspect="auto",
              cmap=ListedColormap(COLORS), vmin=0, vmax=len(REGIONS) - 1, interpolation="nearest")
    harm_mask = np.ma.masked_where(~harm.to_numpy(dtype=bool), np.ones(harm.shape))
    ax.imshow(harm_mask, origin="lower", extent=extent, aspect="auto", cmap=ListedColormap(["#555555"]),
              alpha=0.45, interpolation="nearest")
    ax.plot(extent[:2], extent[:2], "k--", lw=1)
    ax.set_xlabel(r"$\theta_H$ (human accuracy)")
    ax.set_ylabel(r"$\theta_A$ (algorithm accuracy)")
    ax.set_title("Pure equilibria, 2 firms (Mallows)")
    handles = [Patch(color=c, label=r) for r, c in zip(REGIONS, COLORS) if r in set(piv.to_numpy().ravel())]
    handles.append(Patch(color="#555555", alpha=0.45, label="AA eq. but W(AA) < W(HH)"))
    ax.legend(handles=handles, loc="upper left", fontsize=8)
    save(fig, EXP, "equilibrium_regions.png")


if __name__ == "__main__":
    main()
