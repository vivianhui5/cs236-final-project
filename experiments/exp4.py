"""exp4: Kendall tau distance to the truth of a blend of two independent Mallows rankings.

No hiring. The blend uses the market's score, lam * rank_1 + (1 - lam) * rank_2, at every exact
lambda action. Writes results/exp4/{grid,summary}.csv.
"""

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one BLAS thread per worker process

import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from monoculture.analysis import mean_se
from monoculture.game import lam_actions, lam_breakpoints, lam_cell
from monoculture.io import (checkpoint_dir, load_pickle, results_dir, save_config, save_csv,
                            save_pickle)
from monoculture.mallows import kendall_tau_distance, sample_mallows
from monoculture.market import _SCORE_SCALE


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--theta-min", type=float, default=0.1)
    p.add_argument("--theta-max", type=float, default=2.0)
    p.add_argument("--theta-step", type=float, default=0.1)
    p.add_argument("--trials", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default="exp4")
    p.add_argument("--fresh", action="store_true", help="discard saved partial results")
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
    # Kendall tau of the blend at each lambda, shape (lambdas, trials).
    # S = lam * rank_1 + (1 - lam) * rank_2, lower better. lam is the weight on ranking 1.
    # Same integer key as Market, so a tie in S is broken by `tiebreak` and not by argsort.
    lams = np.asarray(lams, dtype=float)
    trials, n = pos_a.shape
    parts = []
    for start in range(0, len(lams), 20):  # blocks of 20 lambdas bound the memory use
        block = lams[start:start + 20]
        score = block[:, None, None] * pos_a[None] + (1.0 - block[:, None, None]) * pos_b[None]
        keys = np.rint(score * _SCORE_SCALE).astype(np.int64) * n + tiebreak[None]
        pos = np.argsort(np.argsort(keys, axis=2), axis=2)  # rank of each candidate in the blend
        parts.append(kendall_tau_distance(pos.reshape(-1, n)).reshape(len(block), trials))
    return np.concatenate(parts, axis=0)


def reference_tau(theta1, theta2, tau1, tau2):
    # Compare the blend to the more accurate ranking. Equal accuracy uses the average,
    # so a luckier sample is not treated as the thing to beat.
    if np.isclose(theta1, theta2):
        return 0.5 * (tau1 + tau2)
    return tau1 if theta1 > theta2 else tau2


def setup(args):
    thetas = lin_grid(args.theta_min, args.theta_max, args.theta_step)
    lams = lam_actions(args.n)
    rng = np.random.default_rng(args.seed)
    # One uniform matrix per ranking, shared across thetas, as in Market.with_private_theta.
    # The two rankings stay independent, including on the diagonal.
    u1 = rng.random((args.trials, args.n))
    u2 = rng.random((args.trials, args.n))
    tie = rng.permuted(np.tile(np.arange(args.n), (args.trials, 1)), axis=1)
    return thetas, lams, u1, u2, tie


def run_row(job):
    # Every theta2 for one theta1. Rebuilds the same draws from the seed.
    args, th1, part = job
    if part.exists():
        return th1, 0.0, True
    t0 = time.time()
    thetas, lams, u1, u2, tie = setup(args)
    i_eq = int(np.argmin(np.abs(lams - 0.5)))
    lam_eq = float(lams[i_eq])
    ties = set(lam_breakpoints(args.n).tolist())
    is_int = np.array([lam not in ties for lam in lams])
    pos1 = sample_mallows(th1, u1)
    tau1 = kendall_tau_distance(pos1)
    t1_mean, t1_se = mean_se(tau1, axis=0)
    rows, summaries = [], []
    for th2 in thetas:
        th2 = float(th2)
        pos2 = sample_mallows(th2, u2)
        tau2 = kendall_tau_distance(pos2)
        per_trial = blend_taus(pos1, pos2, lams, tie)
        ref = reference_tau(th1, th2, tau1, tau2)
        delta = ref[None, :] - per_trial
        tau_mean, tau_se = mean_se(per_trial, axis=1)
        delta_mean, delta_se = mean_se(delta, axis=1)
        ref_mean = float(ref.mean())
        t2_mean, t2_se = mean_se(tau2, axis=0)
        # Lower tau is better. Ties break toward the lower lambda.
        i_best = int(np.argmin(tau_mean))
        for i, lam in enumerate(lams):
            rows.append({
                "n": args.n, "theta1": th1, "theta2": th2, "lam": float(lam),
                "lam_tie": not is_int[i],
                "tau1": float(t1_mean), "tau2": float(t2_mean), "tau_ref": ref_mean,
                "tau": float(tau_mean[i]), "tau_se": float(tau_se[i]),
                "delta": float(delta_mean[i]), "delta_se": float(delta_se[i]),
                "rel": float(delta_mean[i] / ref_mean),
            })
        summary = {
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
        }
        lo, hi, is_tie = lam_cell(args.n, lams[i_best])
        # Best over interval actions only, for comparison with the tie points.
        j = int(np.flatnonzero(is_int)[np.argmin(tau_mean[is_int])])
        summary.update({
            "lam_best_lo": lo, "lam_best_hi": hi, "lam_best_is_tie": is_tie,
            "lam_best_int": float(lams[j]), "tau_best_int": float(tau_mean[j]),
            "delta_best_int": float(delta_mean[j]),
        })
        summaries.append(summary)
    save_pickle((rows, summaries), part)
    return th1, time.time() - t0, False


def main():
    args = parse_args()
    if args.quick:
        args.trials, args.theta_step = 1_000, 0.5
        args.theta_min, args.theta_max, args.out = 0.5, 2.0, args.out + "_quick"
    out = results_dir(args.out)
    parts = checkpoint_dir(out, args)
    save_config(out, args)
    thetas, lams, *_ = setup(args)
    print(f"{len(thetas)} theta1 rows x {len(thetas)} theta2, {len(lams)} lambdas, "
          f"{args.workers} workers", flush=True)

    jobs = [(args, float(th), parts / f"theta1_{th:.4f}.pkl") for th in thetas]
    start = time.time()
    with Pool(args.workers) as pool:
        for i, (th1, secs, cached) in enumerate(pool.imap_unordered(run_row, jobs), 1):
            note = "cached" if cached else f"{secs:.0f}s"
            print(f"[{i}/{len(jobs)}] theta1={th1:.2f} done ({note}), "
                  f"elapsed {time.time() - start:.0f}s", flush=True)

    rows, summaries = [], []
    for _, _, part in jobs:
        r, s_ = load_pickle(part)
        rows += r
        summaries += s_
    save_csv(pd.DataFrame(rows), out / "grid.csv")
    save_csv(pd.DataFrame(summaries), out / "summary.csv")
    print(f"done in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
