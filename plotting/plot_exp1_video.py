"""Welfare heatmap as theta_private moves from the first summary row to the last."""

import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D

from common import fmt_theta, load
from monoculture.io import REPO_ROOT, RESULTS_DIR

EXP = sys.argv[1] if len(sys.argv) > 1 else "exp1_video"


def main():
    grid = load(EXP, "grid.csv")
    summary = load(EXP, "summary.csv")
    grid["theta_private"] = grid.theta_private.round(8)
    summary["theta_private"] = summary.theta_private.round(8)
    thetas = summary.theta_private.tolist()

    images = {}
    nash_at = []
    for theta in thetas:
        g = grid[np.isclose(grid.theta_private, theta)]
        lams = sorted(g.lam1.unique())
        images[theta] = g.pivot(index="lam2", columns="lam1", values="W").loc[lams, lams].to_numpy()
        nash = g[g.is_nash]
        if nash.empty:
            nash_at.append((np.nan, np.nan))
        else:
            best = nash.loc[nash.W.idxmax()]
            nash_at.append((best.lam1, best.lam2))

    # Scale from the frame that contains the overall maximum, so the top of the
    # range is not crushed by the very low welfare at low private accuracy.
    best_theta = max(thetas, key=lambda theta: images[theta].max())
    vmin = float(images[best_theta].min())
    vmax = float(images[best_theta].max())
    fig, ax = plt.subplots(figsize=(5.6, 5.2), layout="constrained")
    im = ax.imshow(images[thetas[0]], origin="lower", extent=[0, 1, 0, 1],
                   vmin=vmin, vmax=vmax, cmap="viridis", aspect="equal")
    fig.colorbar(im, ax=ax, fraction=0.046, label="welfare W")
    trail_w, = ax.plot([], [], color="orange", lw=1.5)
    trail_n, = ax.plot([], [], color="red", lw=1.2)
    nash_pts = ax.scatter([], [], s=70, facecolors="none", edgecolors="red", linewidths=1.5, zorder=3)
    star = ax.scatter([], [], marker="*", s=160, c="orange", edgecolors="k", linewidths=0.4, zorder=4)
    ax.grid(False)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel(r"$\lambda_1$ (weight on public)")
    ax.set_ylabel(r"$\lambda_2$")
    ax.legend(handles=[
        Line2D([0], [0], marker="o", color="none", markeredgecolor="red", markerfacecolor="none", label="Nash"),
        Line2D([0], [0], marker="*", color="none", markeredgecolor="k", markerfacecolor="orange",
               markersize=12, label="max W"),
    ], loc="lower left", fontsize=8)

    theta_public = json.loads((RESULTS_DIR / EXP / "config.json").read_text())["theta_public"]

    def draw(i):
        theta = thetas[i]
        selected = np.isclose(grid.theta_private.to_numpy(), theta) & grid.is_nash.to_numpy()
        g = grid[selected]
        im.set_data(images[theta])
        trail_w.set_data(summary.lam1_opt.iloc[: i + 1], summary.lam2_opt.iloc[: i + 1])
        trail_n.set_data([p[0] for p in nash_at[: i + 1]], [p[1] for p in nash_at[: i + 1]])
        if g.empty:
            nash_pts.set_offsets(np.empty((0, 2)))
        else:
            nash_pts.set_offsets(g[["lam1", "lam2"]].to_numpy())
        star.set_offsets([[summary.lam1_opt.iloc[i], summary.lam2_opt.iloc[i]]])
        ax.set_title(
            rf"$\theta_{{public}}$ = {fmt_theta(theta_public)},  "
            rf"$\theta_{{private}}$ = {theta:.3f}"
        )
        return im

    fig_dir = RESULTS_DIR / EXP / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for i, name in ((0, "frame_start.png"), (len(thetas) - 1, "frame_end.png")):
        draw(i)
        fig.savefig(fig_dir / name)
        print(f"  wrote {(fig_dir / name).relative_to(REPO_ROOT)}")

    anim = FuncAnimation(fig, draw, frames=len(thetas), blit=False)
    gif = fig_dir / "heatmap.gif"
    anim.save(gif, writer=PillowWriter(fps=5))
    plt.close(fig)
    print(f"  wrote {gif.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
