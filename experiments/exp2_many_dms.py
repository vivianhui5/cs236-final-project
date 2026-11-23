"""Shared lam, m firms; optional fixed hired fractions with scaled candidate pools."""

import argparse
import itertools
import math
import time

import pandas as pd

from monoculture import Market, best_response, lam_grid
from monoculture.io import experiment_name, floats, ints, results_dir, save_config, save_csv, strs


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--hire-fractions", type=floats, default=None,
                   help="Scale n=m*k/f for each fraction; writes exp2_fixed_fraction instead")
    p.add_argument("--ms", type=ints, default="2,3,4,6,8")
    p.add_argument("--ks", type=ints, default="1,3")
    p.add_argument("--theta-public", type=floats, default=f"{1 / 0.7 - 1}")
    p.add_argument("--theta-private", type=floats, default=f"{1 / 0.8 - 1},{1 / 0.9 - 1}")
    p.add_argument("--values", type=strs, default="gaussian")
    p.add_argument("--lam-step", type=float, default=0.05)
    p.add_argument("--trials", type=int, default=5_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ranking", choices=["mallows", "rum"], default="mallows")
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.quick:
        args.trials, args.lam_step, args.ms, args.ks = 1_000, 0.25, [2, 4], [1]
    if args.hire_fractions is not None:
        if not args.hire_fractions or any(not 0 < f <= 1 for f in args.hire_fractions):
            raise SystemExit("hire fractions must be in (0, 1]")
        for f, m, k in itertools.product(args.hire_fractions, args.ms, args.ks):
            if not math.isclose(m * k / f, round(m * k / f), rel_tol=0, abs_tol=1e-9):
                raise SystemExit(f"fraction {f} requires a noninteger pool for m={m}, k={k}")
    base = "exp2_fixed_fraction" if args.hire_fractions is not None else "exp2_many_dms"
    out = results_dir(experiment_name(base, args.ranking))
    save_config(out, args)
    grid = lam_grid(args.lam_step)

    sweeps, summaries = [], []
    start = time.time()
    for fraction, values, m, k, theta_a, theta_p in itertools.product(
        args.hire_fractions if args.hire_fractions is not None else [None],
        args.values, args.ms, args.ks, args.theta_public, args.theta_private
    ):
        n = args.n if fraction is None else round(m * k / fraction)
        if m * k > n:
            print(f"  skipping m={m}, k={k}: m*k > n")
            continue
        cfg = dict(values=values, m=m, k=k, theta_public=theta_a, theta_private=theta_p)
        if fraction is not None:
            cfg.update(n=n, hire_fraction=fraction)
        market = Market(n, k, theta_a, [theta_p] * m, values, args.trials, args.seed, ranking=args.ranking)
        public = market.public_baseline()
        rows = []
        for lam in grid:
            o = market.evaluate(lam)
            br_lam, br_u = best_response(market, 0, [lam] * m, grid)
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
