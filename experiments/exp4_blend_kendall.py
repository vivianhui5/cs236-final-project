"""Kendall tau of a blend of two Mallows rankings. Writes results/exp4_blend_kendall/{grid,summary}.csv."""

import argparse
import time

import numpy as np
import pandas as pd

from monoculture.game import lam_grid
from monoculture.io import experiment_name, results_dir, save_config, save_csv
from monoculture.mallows import kendall_tau_distance, sample_mallows
from monoculture.rum import sample_rum
from monoculture.values import distribution_scale, expected_order_statistics

_SCORE_SCALE = 1_000_000


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--theta-min", type=float, default=0.1)
    p.add_argument("--theta-max", type=float, default=2.0)
    p.add_argument("--theta-step", type=float, default=0.1)
    p.add_argument("--lam-step", type=float, default=0.01)
    p.add_argument("--trials", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ranking", choices=["mallows", "rum"], default="mallows")
    p.add_argument("--values", default="gaussian", help="latent skills for the Gaussian RUM")
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def lin_grid(start, stop, step):
    count = int(round((stop - start) / step))
    if count < 1:
        raise ValueError(f"need at least two points from {start} to {stop} with step {step}")
    grid = np.round(start + np.arange(count + 1) * step, 10)
    if not np.isclose(grid[-1], stop):
        raise ValueError(f"step {step} does not land on {stop} starting at {start}")
    return grid


def blend_taus(pos_a, pos_b, lams, tiebreak):
    # S = lam * rank_1 + (1 - lam) * rank_2, lower better. lam is the weight on ranking 1.
    # Same integer key as Market, so a tie in S is broken by `tiebreak` and not by argsort.
    lams = np.asarray(lams, dtype=float)
    parts = []
    for start in range(0, len(lams), 20):
        block = lams[start:start + 20]
        n = pos_a.shape[1]
        score = block[:, None, None] * pos_a[None] + (1.0 - block[:, None, None]) * pos_b[None]
        keys = np.rint(score * _SCORE_SCALE).astype(np.int64) * n + tiebreak[None]
        order = np.argsort(keys, axis=2)
        pos = np.empty_like(order)
        n_lam, trials, _ = order.shape
        pos[np.arange(n_lam)[:, None, None], np.arange(trials)[None, :, None], order] = np.arange(n)
        inv = pos[:, :, :, None] > pos[:, :, None, :]
        parts.append(np.triu(inv, k=1).sum(axis=(2, 3)))
    return np.concatenate(parts, axis=0)


def reference_tau(theta1, theta2, tau1, tau2):
    # Compare the blend to the more accurate ranking. Equal accuracy uses the average,
    # so a luckier sample is not treated as the thing to beat.
    if np.isclose(theta1, theta2):
        return 0.5 * (tau1 + tau2)
    return tau1 if theta1 > theta2 else tau2


def _mean_se(x, axis):
    return x.mean(axis=axis), x.std(axis=axis) / np.sqrt(x.shape[axis])


def main():
    args = parse_args()
    if args.quick:
        args.trials, args.theta_step, args.lam_step = 1_000, 0.5, 0.25
        args.theta_min, args.theta_max = 0.5, 2.0
    out = results_dir(experiment_name("exp4_blend_kendall", args.ranking))
    save_config(out, args)

    thetas = lin_grid(args.theta_min, args.theta_max, args.theta_step)
    lams = lam_grid(args.lam_step)
    lam_eq = float(lams[int(np.argmin(np.abs(lams - 0.5)))])
    i_eq = int(np.argmin(np.abs(lams - lam_eq)))

    rng = np.random.default_rng(args.seed)
    if args.ranking == "rum":
        # One noise matrix per ranking, shared across thetas, as in Market.with_private_theta.
        z1 = rng.standard_normal((args.trials, args.n))
        z2 = rng.standard_normal((args.trials, args.n))
        tie = rng.permuted(np.tile(np.arange(args.n), (args.trials, 1)), axis=1)
        latent = expected_order_statistics(args.values, args.n)
        scale = distribution_scale(args.values)
        pos1 = {float(th): sample_rum(float(th), z1, latent, scale) for th in thetas}
        pos2 = {float(th): sample_rum(float(th), z2, latent, scale) for th in thetas}
    else:
        # One uniform matrix per ranking, shared across thetas, as in Market.with_private_theta.
        # The two rankings stay independent, including on the diagonal.
        u1 = rng.random((args.trials, args.n))
        u2 = rng.random((args.trials, args.n))
        tie = rng.permuted(np.tile(np.arange(args.n), (args.trials, 1)), axis=1)
        pos1 = {float(th): sample_mallows(float(th), u1) for th in thetas}
        pos2 = {float(th): sample_mallows(float(th), u2) for th in thetas}
    tau1 = {th: kendall_tau_distance(pos) for th, pos in pos1.items()}
    tau2 = {th: kendall_tau_distance(pos) for th, pos in pos2.items()}

    rows, summaries = [], []
    start = time.time()
    for th1 in thetas:
        th1 = float(th1)
        for th2 in thetas:
            th2 = float(th2)
            per_trial = blend_taus(pos1[th1], pos2[th2], lams, tie)
            ref = reference_tau(th1, th2, tau1[th1], tau2[th2])
            delta = ref[None, :] - per_trial
            tau_mean, tau_se = _mean_se(per_trial, axis=1)
            delta_mean, delta_se = _mean_se(delta, axis=1)
            ref_mean = float(ref.mean())
            t1_mean, t1_se = _mean_se(tau1[th1], axis=0)
            t2_mean, t2_se = _mean_se(tau2[th2], axis=0)
            # Lower tau is better. Ties break toward the lower lambda, as in best_response.
            i_best = int(np.argmin(tau_mean))
            for i, lam in enumerate(lams):
                rows.append({
                    "n": args.n, "theta1": th1, "theta2": th2, "lam": float(lam),
                    "tau1": float(t1_mean), "tau2": float(t2_mean), "tau_ref": ref_mean,
                    "tau": float(tau_mean[i]), "tau_se": float(tau_se[i]),
                    "delta": float(delta_mean[i]), "delta_se": float(delta_se[i]),
                    "rel": float(delta_mean[i] / ref_mean),
                })
            summaries.append({
                "n": args.n, "trials": args.trials,
                "theta1": th1, "theta2": th2,
                "tau1": float(t1_mean), "tau1_se": float(t1_se),
                "tau2": float(t2_mean), "tau2_se": float(t2_se),
                "tau_ref": ref_mean,
                "lam_eq": lam_eq,
                "tau_eq": float(tau_mean[i_eq]), "tau_eq_se": float(tau_se[i_eq]),
                "delta_eq": float(delta_mean[i_eq]), "delta_eq_se": float(delta_se[i_eq]),
                "rel_eq": float(delta_mean[i_eq] / ref_mean),
                "lam_best": float(lams[i_best]),
                "tau_best": float(tau_mean[i_best]), "tau_best_se": float(tau_se[i_best]),
                "delta_best": float(delta_mean[i_best]), "delta_best_se": float(delta_se[i_best]),
                "rel_best": float(delta_mean[i_best] / ref_mean),
            })
        print(f"  theta1={th1:.2f} done ({time.time() - start:.0f}s)")

    save_csv(pd.DataFrame(rows), out / "grid.csv")
    save_csv(pd.DataFrame(summaries), out / "summary.csv")


if __name__ == "__main__":
    main()
