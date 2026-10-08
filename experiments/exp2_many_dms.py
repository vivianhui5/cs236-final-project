"""Experiment 2: many decision makers (symmetric blending weights).

For m decision makers each hiring k of n candidates, sweep a common weight lam
(everyone uses the same lam; lam = weight on the PUBLIC ranking). For each lam
we also compute one DM's best unilateral deviation (by symmetry any DM works),
which identifies symmetric Nash equilibria on the grid (best response == lam).

Outputs (results/exp2_many_dms/):
  sweep.csv    one row per (config, lam): welfare, efficiency, recovery of the
               true top-mk, best-response lam and deviation gain
  summary.csv  one row per config: all-public vs all-private vs best symmetric
               welfare, symmetric equilibria, recovery vs. public top-mk
"""

import argparse
import itertools
import time

import pandas as pd

from monoculture import Market, best_response, lam_grid
from monoculture.io import floats, ints, results_dir, save_config, save_csv, strs


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--ms", type=ints, default="2,3,4,6,8")
    p.add_argument("--ks", type=ints, default="1,3")
    p.add_argument("--phi-public", type=floats, default="0.7")
    p.add_argument("--phi-private", type=floats, default="0.8,0.9")
    p.add_argument("--values", type=strs, default="uniform")
    p.add_argument("--lam-step", type=float, default=0.05)
    p.add_argument("--trials", type=int, default=5_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.quick:
        args.trials, args.lam_step, args.ms, args.ks = 1_000, 0.25, [2, 4], [1]
    out = results_dir("exp2_many_dms")
    save_config(out, args)
    grid = lam_grid(args.lam_step)

    sweeps, summaries = [], []
    start = time.time()
    for values, m, k, phi_a, phi_p in itertools.product(
        args.values, args.ms, args.ks, args.phi_public, args.phi_private
    ):
        if m * k > args.n:
            print(f"  skipping m={m}, k={k}: m*k > n")
            continue
        cfg = dict(values=values, m=m, k=k, phi_public=phi_a, phi_private=phi_p)
        market = Market(args.n, k, phi_a, [phi_p] * m, values, args.trials, args.seed)
        public = market.public_baseline()
        rows = []
        for lam in grid:
            o = market.evaluate(lam)
            br_lam, br_u, _ = best_response(market, 0, [lam] * m, grid)
            rows.append({
                **cfg, "lam": lam,
                "W": o.welfare, "W_se": o.welfare_se, "efficiency": o.efficiency,
                "U_mean": o.utility.mean(),
                "overlap": o.overlap, "jaccard": o.jaccard, "jaccard_se": o.jaccard_se,
                "jaccard_public_topk": public["jaccard"],
                "br_lam": br_lam, "deviation_gain": br_u - o.utility[0],
                "is_symmetric_nash": br_u <= o.utility[0],
            })
        s = pd.DataFrame(rows)
        sweeps.append(s)

        pub, priv = s[s.lam == 1.0].iloc[0], s[s.lam == 0.0].iloc[0]
        opt = s.loc[s.W.idxmax()]
        nash = s[s.is_symmetric_nash]
        summaries.append({
            **cfg,
            "W_public": pub.W, "W_private": priv.W, "W_se": pub.W_se,
            "lam_opt": opt.lam, "W_opt": opt.W, "efficiency_opt": opt.efficiency,
            "opt_beats_both": opt.W > max(pub.W, priv.W),
            "opt_is_symmetric_nash": bool(opt.is_symmetric_nash),
            "opt_deviation_gain": opt.deviation_gain,
            "symmetric_nash_lams": ";".join(f"{x:g}" for x in nash.lam),
            "W_nash_mean": nash.W.mean() if len(nash) else float("nan"),
            "jaccard_public_topk": public["jaccard"],
            "jaccard_all_public": pub.jaccard, "jaccard_all_private": priv.jaccard,
            "jaccard_at_opt": opt.jaccard,
            "jaccard_max": s.jaccard.max(), "lam_jaccard_max": s.loc[s.jaccard.idxmax(), "lam"],
        })
        print(f"  {cfg} done ({time.time() - start:.0f}s)")

    save_csv(pd.concat(sweeps, ignore_index=True), out / "sweep.csv")
    save_csv(pd.DataFrame(summaries), out / "summary.csv")


if __name__ == "__main__":
    main()
