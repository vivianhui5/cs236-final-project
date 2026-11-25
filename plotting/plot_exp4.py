"""Figure for experiments/exp4.py: does blending two Mallows rankings get closer to the truth?

Usage: python plotting/plot_exp4.py [results_name], default exp4.
Ranking 1 is drawn as the public ranking (x, theta_pub) and ranking 2 as the private one
(y, theta_priv). Only theta_pub >= theta_priv is drawn; the other half mirrors it.
(a) and (b): Kendall-tau inversions removed relative to the more accurate ranking, in percent,
at equal weight (lambda = 0.5) and at the best lambda. (c): the best lambda, the weight on public.
On the drawn half the public ranking is the more accurate one, so the figures call it that.
blend.png has all three panels. blend_best.png and blend_best_vertical.png have (b) and (c)
only, side by side and stacked.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

from style import DIVERGING, LAM_LABEL, SEQUENTIAL, load, save, setting, theta

EXP = sys.argv[1] if len(sys.argv) > 1 else "exp4"


def lower_triangle(summary, column):
    # Rows are theta_2, columns theta_1; keep theta_1 >= theta_2.
    thetas = np.sort(summary.theta1.unique())
    z = summary.pivot(index="theta2", columns="theta1", values=column).loc[thetas, thetas]
    z = z.to_numpy(dtype=float, copy=True)
    i = np.arange(len(thetas))
    z[i[:, None] > i[None, :]] = np.nan
    return thetas, z


def heat(ax, thetas, z, cmap, norm):
    step = float(np.diff(thetas).mean())
    lo, hi = thetas[0] - step / 2, thetas[-1] + step / 2
    im = ax.imshow(z, origin="lower", extent=[lo, hi, lo, hi], cmap=cmap, norm=norm,
                   interpolation="nearest")
    ticks = np.arange(0.5, thetas[-1] + 1e-9, 0.5)
    ax.set(xlabel=theta("pub"), ylabel=theta("priv"), xticks=ticks, yticks=ticks)
    ax.grid(False)
    return im


def colorbar(fig, im, axes, label, fmt, **kw):
    cb = fig.colorbar(im, ax=axes, location="bottom", fraction=0.06, aspect=30, **kw)
    cb.set_label(label)
    cb.formatter = plt.FuncFormatter(fmt)
    cb.update_ticks()


PCT = lambda v, _: "0" if abs(v) < 1e-9 else f"{v:+.0f}%".replace("-", "−")
GAIN_LABEL = "inversions removed vs. the public ranking"


def best_panels(fig, b, c, thetas, best, lam, titles):
    # The blend at the best lambda and the best lambda itself.
    top = float(np.nanmax(best))
    im = heat(b, thetas, best, DIVERGING, plt.Normalize(-top, top))
    b.set_title(titles[0], loc="left")
    colorbar(fig, im, b, GAIN_LABEL, PCT)
    im = heat(c, thetas, lam, SEQUENTIAL, plt.Normalize(np.nanmin(lam), 1.0))
    c.set_title(titles[1], loc="left")
    colorbar(fig, im, c, LAM_LABEL, lambda v, _: f"{v:.2f}")


def main():
    s = load(EXP, "summary.csv")
    thetas, eq = lower_triangle(s, "rel_eq")
    _, best = lower_triangle(s, "rel_best")
    _, lam = lower_triangle(s, "lam_best")
    eq, best = 100 * eq, 100 * best
    r = s.iloc[0]
    title = f"Blending two independent Mallows rankings {setting(n=r.n)}"
    # One symmetric scale for (a) and (b), centered at 0: green helps, magenta hurts. Losses
    # beyond the largest gain (only equal weight with very unequal accuracies) saturate.
    top = float(np.nanmax([eq, best]))
    norm = plt.Normalize(-top, top)

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 3.4), layout="constrained")
    im = heat(a, thetas, eq, DIVERGING, norm)
    a.contour(thetas, thetas, np.ma.masked_invalid(eq), levels=[0], colors="k", linewidths=0.7)
    a.set_title(r"(a) Equal weight, $\lambda = 0.5$", loc="left")
    heat(b, thetas, best, DIVERGING, norm)
    b.set_title(r"(b) At the best $\lambda$", loc="left")
    colorbar(fig, im, [a, b], GAIN_LABEL, PCT,
             extend="min" if np.nanmin(eq) < -top else "neither")
    im = heat(c, thetas, lam, SEQUENTIAL, plt.Normalize(np.nanmin(lam), 1.0))
    c.set_title(r"(c) The best $\lambda$", loc="left")
    colorbar(fig, im, c, LAM_LABEL, lambda v, _: f"{v:.2f}")
    fig.suptitle(title)
    save(fig, EXP, "blend")

    titles = (r"(a) At the best $\lambda$", r"(b) The best $\lambda$")
    for name, shape, size in (("blend_best", (1, 2), (5.2, 3.4)),
                              ("blend_best_vertical", (2, 1), (3.0, 6.4))):
        fig, (b, c) = plt.subplots(*shape, figsize=size, layout="constrained")
        best_panels(fig, b, c, thetas, best, lam, titles)
        fig.suptitle(title.replace(" independent", "\nindependent") if shape == (2, 1) else title)
        save(fig, EXP, name)


if __name__ == "__main__":
    main()
