"""Figures for experiments/exp0.py: K&R Figure 3, and the same game with blending.

Usage: python plotting/plot_exp0.py [results_name], default exp0. Draws whatever CSVs exist:
  equilibrium_regions.png / _mc.png   binary game (equilibria.csv / equilibria_mc.csv)
  comparison.png / _mc.png            binary game next to the blended game (equilibria_blend*.csv)
  comparison_vertical.png / _mc.png   the same, binary game above the blended game
x is the private accuracy theta_priv (K&R's theta_H), y the public accuracy theta_pub (theta_A).

Binary panel: AA (both public is an equilibrium), HH (both private), AH (one of each), AA+HH
(both). Hatched: AA is an equilibrium but HH has higher welfare, K&R's monoculture harm. Exact
data is drawn as smooth regions; Monte Carlo one block per grid cell, so its sampling stays
visible, with the exact boundaries dashed on top when the exact CSV exists.

Blended panel: color is the highest-welfare symmetric Nash lambda (gray: none). Red: all-public
is Nash but some profile has higher welfare. In the comparison figures K&R's harm band is
outlined in white-and-black dashes on both panels, so its position in the blended game is visible.
"""

import json
import sys
from fractions import Fraction

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from matplotlib.patheffects import withStroke

from monoculture import lam_actions
from style import RED, SEQUENTIAL, load, results_path, save, theta

EXP = sys.argv[1] if len(sys.argv) > 1 else "exp0"
# Region colors sampled from K&R Figure 3, so the replication reads like the original.
REGIONS = ["AA", "AH", "HH", "AA+HH"]
COLORS = {"AA": "#d2e4cc", "AH": "#929fd8", "HH": "#ecb2b1", "AA+HH": "#f2d98a", "harm": "#7f7f7f"}
NO_NASH = "#bdbdbd"
BAND_EDGE = [withStroke(linewidth=2.6, foreground="k")]  # white dashes readable on any color
BIG = 1e9
RC = {"axes.grid": False, "axes.spines.top": True, "axes.spines.right": True,
      "hatch.color": "#808080", "hatch.linewidth": 1.0}


def pivot(df, col):
    # Columns theta_H, rows theta_A.
    th_h, th_a = np.sort(df.theta_h.unique()), np.sort(df.theta_a.unique())
    z = df.pivot(index="theta_a", columns="theta_h", values=col).loc[th_a, th_h]
    return th_h, th_a, z.to_numpy(float)


def margins(df):
    # d_a >= 0: AA is an equilibrium; d_h >= 0: HH is; harm > 0: AA is and HH has higher welfare.
    th_h, th_a, _ = pivot(df, "u_AA")
    g = lambda col: pivot(df, col)[2]
    d_a, d_h = g("u_AA") - g("u_HA"), g("u_HH") - g("u_AH")
    return th_h, th_a, d_a, d_h, np.minimum(d_a, g("W_HH") - g("W_AA"))


def edges(t):
    return np.concatenate([[t[0]], (t[:-1] + t[1:]) / 2, [t[-1]]])


def hatch_cells(ax, th_h, th_a, mask, hatch="\\", color="#808080"):
    if not mask.any():
        return
    cells = np.ma.masked_where(~mask, np.ones(mask.shape))
    ax.pcolor(edges(th_h), edges(th_a), cells, cmap=ListedColormap([COLORS["harm"]]), alpha=0.15)
    with plt.rc_context({"hatch.color": color}):  # hatch color is read when the artist is made
        ax.pcolor(edges(th_h), edges(th_a), cells, facecolor="none", hatch=hatch, edgecolor="none")


def draw_smooth(ax, th_h, th_a, d_a, d_h, harm):
    X, Y = np.meshgrid(th_h, th_a)
    ax.set_facecolor(COLORS["AA"])
    ax.contourf(X, Y, d_h, levels=[0, BIG], colors=[COLORS["HH"]])
    ax.contourf(X, Y, np.maximum(d_a, d_h), levels=[-BIG, 0], colors=[COLORS["AH"]])
    if (np.minimum(d_a, d_h) > 0).any():
        ax.contourf(X, Y, np.minimum(d_a, d_h), levels=[0, BIG], colors=[COLORS["AA+HH"]])
    if (harm > 0).any():
        ax.contourf(X, Y, harm, levels=[0, BIG], colors=[COLORS["harm"]], alpha=0.15)
        ax.contourf(X, Y, harm, levels=[0, BIG], colors="none", hatches=["\\"])


def draw_cells(ax, th_h, th_a, d_a, d_h, harm):
    code = np.where(d_a >= 0, np.where(d_h >= 0, 3, 0), np.where(d_h >= 0, 2, 1))
    ax.pcolormesh(edges(th_h), edges(th_a), code, cmap=ListedColormap([COLORS[r] for r in REGIONS]),
                  vmin=-0.5, vmax=3.5)
    hatch_cells(ax, th_h, th_a, harm > 0)


def boundary_at(th_h, th_a, margin, x):
    # theta_A where margin first turns nonnegative in the column nearest theta_H = x
    col = margin[:, np.argmin(np.abs(th_h - x))]
    idx = np.flatnonzero(col >= 0)
    return th_a[idx[0]] if len(idx) else th_a[-1]


def axes_setup(ax, th_h):
    lo, hi = th_h[0], th_h[-1]
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ticks = [t for t in ax.get_xticks() if lo < t <= hi]
    ax.set(xticks=ticks, yticks=ticks, xlabel=theta("priv"), ylabel=theta("pub"))


def draw_binary(ax, csv):
    mc = csv.endswith("_mc.csv")
    th_h, th_a, d_a, d_h, harm = margins(load(EXP, csv))
    if not mc:
        draw_smooth(ax, th_h, th_a, d_a, d_h, harm)
        lines = (th_h, th_a, d_a, d_h)
    else:
        draw_cells(ax, th_h, th_a, d_a, d_h, harm)
        exact = results_path(EXP, "equilibria.csv").exists()
        lines = margins(load(EXP, "equilibria.csv"))[:4] if exact else None
    if lines is not None:
        X, Y = np.meshgrid(lines[0], lines[1])
        for m in lines[2:]:
            ax.contour(X, Y, m, levels=[0], colors="k", linestyles="--", linewidths=1.5)

    lo, span = th_h[0], th_h[-1] - th_h[0]
    ax.text(lo + 0.25 * span, lo + 0.625 * span, "$AA$", ha="center", va="center", fontsize=12)
    ax.text(lo + 0.625 * span, lo + 0.25 * span, "$HH$", ha="center", va="center", fontsize=12)
    x_ah = lo + 0.76 * span
    a_star = boundary_at(th_h, th_a, d_a, x_ah)
    if a_star > x_ah:
        ax.text(x_ah, (x_ah + a_star) / 2 + 0.005 * span, "$AH$", ha="center", va="center",
                fontsize=12)
    x_star = lo + 0.61 * span
    ax.text(x_star, boundary_at(th_h, th_a, d_a, x_star) - 0.03 * span, "$A*$",
            ha="center", va="center", fontsize=12)
    ax.text(x_star + 0.05 * span, x_star + 0.0175 * span, "$H*$", ha="center", va="center",
            fontsize=12)
    axes_setup(ax, th_h)
    return th_h, th_a, harm, mc


def outline_band(ax, band):
    # K&R's harm band. MC data is drawn as cells, so its outline follows cell edges: the cell mask
    # is upsampled with nearest neighbors and contoured, which traces each cell's boundary.
    th_h, th_a, harm, cells = band
    kw = dict(levels=[0], colors="w", linestyles="--", linewidths=1.5, path_effects=BAND_EDGE)
    if not cells:
        ax.contour(*np.meshgrid(th_h, th_a), harm, **kw)
        return
    up = 8
    fine = lambda t: np.linspace(edges(t)[0], edges(t)[-1], len(t) * up)
    mask = np.kron((harm > 0).astype(float), np.ones((up, up))) - 0.5
    ax.contour(*np.meshgrid(fine(th_h), fine(th_a)), mask, **kw)


def draw_blend(fig, ax, csv):
    df = load(EXP, csv)
    th_h, th_a, lam = pivot(df, "lam_sym_nash")
    harm = pivot(df, "monoculture_harm")[2] > 0

    acts = lam_actions(config_n(csv))
    bounds = np.concatenate([[-0.5], (acts[:-1] + acts[1:]) / 2, [1.5]])
    cmap = ListedColormap(SEQUENTIAL(np.linspace(0, 1, len(acts))))
    cmap.set_bad(NO_NASH)
    im = ax.pcolormesh(edges(th_h), edges(th_a), np.ma.masked_invalid(lam), cmap=cmap,
                       norm=BoundaryNorm(bounds, cmap.N))
    # Solid fill: the band is a few cells wide. All-public is the Nash there, so this only covers
    # cells that would otherwise show lambda = 1.
    if harm.any():
        ax.pcolormesh(edges(th_h), edges(th_a), np.ma.masked_where(~harm, np.ones(harm.shape)),
                      cmap=ListedColormap([RED]))
    axes_setup(ax, th_h)

    cb = fig.colorbar(im, ax=ax, ticks=acts, fraction=0.05, pad=0.03)
    cb.ax.set_yticklabels([str(Fraction(a).limit_denominator(60)) for a in acts])
    cb.set_label(r"symmetric Nash $\lambda$")
    cb.ax.minorticks_off()
    return im, bool(np.isnan(lam).any())


def config_n(csv):
    path = results_path(EXP, csv.replace("equilibria", "config").replace(".csv", ".json"))
    return json.loads(path.read_text())["n"] if path.exists() else 3


def comparison(binary_csv, blend_csv, vertical=False):
    with plt.rc_context(RC):
        shape, size = ((2, 1), (6.4, 10.6)) if vertical else ((1, 2), (11.5, 5.3))
        fig, (ax_a, ax_b) = plt.subplots(*shape, figsize=size, layout="constrained")
        band = draw_binary(ax_a, binary_csv)
        im, gaps = draw_blend(fig, ax_b, blend_csv)
        if vertical:  # an invisible colorbar slot keeps the stacked panels the same width
            fig.colorbar(im, ax=ax_a, fraction=0.05, pad=0.03).ax.set_visible(False)
        for ax in (ax_a, ax_b):
            outline_band(ax, band)
        n = config_n(blend_csv)
        ax_a.set_title("(a) Binary game: each decision maker plays A ($\\lambda = 1$) or H ($\\lambda = 0$)")
        ax_b.set_title(f"(b) Blended game: each decision maker picks any of the {len(lam_actions(n))} "
                       "exact $\\lambda$ actions")
        kr = Patch(facecolor="#e0e0e0", hatch="\\\\", edgecolor="w", ls="--", lw=1.5,
                   path_effects=BAND_EDGE, label="all-public is Nash, all-private is better")
        new = [Patch(facecolor=RED, label="all-public is Nash, another profile is better")]
        if gaps:
            new.append(Patch(facecolor=NO_NASH, label="no symmetric Nash"))
        for ax, handles in ((ax_a, [kr]), (ax_b, new)):
            ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.11),
                      ncol=len(handles), handlelength=2.4, handleheight=1.3)
        return fig


def single(binary_csv):
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
        draw_binary(ax, binary_csv)
        return fig


def main():
    drawn = False
    for sfx in ["", "_mc"]:
        binary, blend = f"equilibria{sfx}.csv", f"equilibria_blend{sfx}.csv"
        if results_path(EXP, binary).exists():
            save(single(binary), EXP, f"equilibrium_regions{sfx}")
            drawn = True
            if results_path(EXP, blend).exists():
                save(comparison(binary, blend), EXP, f"comparison{sfx}")
                save(comparison(binary, blend, vertical=True), EXP, f"comparison_vertical{sfx}")
    if not drawn:
        load(EXP, "equilibria.csv")  # exits with the "run the experiment first" message


if __name__ == "__main__":
    main()
