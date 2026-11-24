"""Usage: python plotting/plot_exp3.py [results_name], default exp3_heterogeneous."""

import sys

from common import facet_grid, fmt_theta, load, save

EXP = sys.argv[1] if len(sys.argv) > 1 else "exp3_heterogeneous"


def label(scheme, lam):
    return "best response" if scheme == "accuracy_aware" else f"equal λ={lam}"


def main():
    deltas = load(EXP, "deltas.csv")
    results = load(EXP, "results.csv")
    noisy_levels = sorted(deltas.theta_noisy.unique())

    fig, axes = facet_grid(2, len(noisy_levels), width=4.5, height=3.3)
    for col, theta_n in enumerate(noisy_levels):
        d = deltas[deltas.theta_noisy == theta_n]
        for (scheme, lam), t in d.groupby(["scheme", "lam"]):
            t = t.sort_values("m")
            style = "k-o" if scheme == "accuracy_aware" else "--"
            axes[0, col].plot(t.m, t.delta_p, style, label=label(scheme, lam))
            axes[1, col].plot(t.m, t.delta_W, style, label=label(scheme, lam))
        axes[0, col].axhline(0, c="k", lw=0.8)
        axes[1, col].axhline(0, c="k", lw=0.8)
        axes[0, col].set_title(f"less accurate DM: $\\theta_p$={fmt_theta(theta_n)}")
        axes[0, col].set_ylabel(r"$\Delta_p$ = J(replaced) − J(with p)")
        axes[1, col].set_ylabel("W(replaced) − W(with p)")
        axes[1, col].set_xlabel("number of decision makers m")
    axes[0, 0].legend(fontsize=7)
    save(fig, EXP, "delta_p.png")

    br = results[(results.scheme == "accuracy_aware") & (results.market == "with_p")]
    fig, axes = facet_grid(1, 2, width=4.5, height=3.3)
    for theta_n, t in br.groupby("theta_noisy"):
        t = t.sort_values("m")
        line, = axes[0, 0].plot(t.m, t.lam_p, "o-", label=f"less accurate DM (θ={fmt_theta(theta_n)})")
        axes[0, 0].plot(t.m, t.lam_others_mean, "s--", c=line.get_color(), label="other DMs (mean)")
        axes[0, 1].plot(t.m, t.U_p, "o-", c=line.get_color(), label=f"less accurate DM (θ={fmt_theta(theta_n)})")
        axes[0, 1].plot(t.m, t.U_others_mean, "s--", c=line.get_color(), label="other DMs (mean)")
    axes[0, 0].set_ylabel(r"best-response $\lambda$ (weight on public)")
    axes[0, 0].set_ylim(-0.05, 1.05)
    axes[0, 1].set_ylabel("expected utility")
    for ax in axes[0]:
        ax.set_xlabel("number of decision makers m")
        ax.legend(fontsize=7)
    fig.suptitle("Accuracy-aware (best-response) weights with one less accurate DM")
    save(fig, EXP, "best_response_weights.png")


if __name__ == "__main__":
    main()
