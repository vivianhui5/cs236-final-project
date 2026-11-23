"""m=2. Sweep (lam1, lam2). Writes results/exp1_two_dms/{grid,summary}.csv."""

import argparse
import itertools
import time

import pandas as pd

from monoculture import Market, lam_grid
from monoculture.analysis import add_deviation_gains
from monoculture.io import experiment_name, floats, ints, results_dir, save_config, save_csv, strs

CONFIG_COLS = ["values", "k", "theta_public", "theta_private"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--ks", type=ints, default="1,3")
    p.add_argument("--theta-public", type=floats, default=f"{1 / 0.5 - 1},{1 / 0.7 - 1}")
    p.add_argument("--theta-private", type=floats,
                   default=f"{1 / 0.6 - 1},{1 / 0.7 - 1},{1 / 0.8 - 1},{1 / 0.9 - 1}")
    p.add_argument("--values", type=strs, default="gaussian")
    p.add_argument("--lam-step", type=float, default=0.05)
    p.add_argument("--trials", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-private-better", action="store_true")
    p.add_argument("--ranking", choices=["mallows", "rum"], default="mallows")
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def summarize(cfg: dict, g: pd.DataFrame, public_jaccard: float) -> dict:
    at = lambda l1, l2: g[(g.lam1 == l1) & (g.lam2 == l2)].iloc[0]
    pub, priv = at(1.0, 1.0), at(0.0, 0.0)
    opt = g.loc[g.W.idxmax()]
    sym = g[g.lam1 == g.lam2]
    sym_opt = sym.loc[sym.W.idxmax()]
    nash = g[g.is_nash]
    best_j = g.loc[g.jaccard.idxmax()]
    return {
        **cfg,
        "W_public": pub.W, "W_private": priv.W, "W_se": pub.W_se,
        "lam1_opt": opt.lam1, "lam2_opt": opt.lam2, "W_opt": opt.W,
        "opt_beats_both": opt.W > max(pub.W, priv.W),
        "opt_is_nash": bool(opt.is_nash),
        "opt_max_deviation_gain": max(opt.gain1, opt.gain2),
        "lam_sym_opt": sym_opt.lam1, "W_sym_opt": sym_opt.W,
        "n_nash": len(nash),
        "nash_profiles": ";".join(f"({r.lam1:g},{r.lam2:g})" for r in nash.itertuples()),
        "W_nash_mean": nash.W.mean() if len(nash) else float("nan"),
        "public_nash": bool(pub.is_nash),
        "jaccard_public_topk": public_jaccard,
        "jaccard_all_public": pub.jaccard, "jaccard_all_private": priv.jaccard,
        "jaccard_at_opt": opt.jaccard,
        "jaccard_max": best_j.jaccard, "lam1_jaccard_max": best_j.lam1, "lam2_jaccard_max": best_j.lam2,
    }


def main():
    args = parse_args()
    if args.quick:
        args.trials, args.lam_step, args.ks, args.values = 2_000, 0.25, [1], ["gaussian"]
    out = results_dir(experiment_name("exp1_two_dms", args.ranking))
    save_config(out, args)
    grid = lam_grid(args.lam_step)

    grids, summaries = [], []
    start = time.time()
    for values, k, theta_a, theta_p in itertools.product(
        args.values, args.ks, args.theta_public, args.theta_private
    ):
        if theta_p >= theta_a and not args.allow_private_better:
            continue
        cfg = dict(values=values, k=k, theta_public=theta_a, theta_private=theta_p)
        market = Market(
            args.n, k, theta_a, [theta_p, theta_p], values, args.trials, args.seed, ranking=args.ranking,
        )
        rows = []
        for lam1, lam2 in itertools.product(grid, grid):
            o = market.evaluate([lam1, lam2])
            rows.append({
                **cfg, "lam1": lam1, "lam2": lam2,
                "U1": o.utility[0], "U2": o.utility[1],
                "U1_se": o.utility_se[0], "U2_se": o.utility_se[1],
                "W": o.welfare, "W_se": o.welfare_se, "efficiency": o.efficiency,
                "overlap": o.overlap, "jaccard": o.jaccard, "jaccard_se": o.jaccard_se,
            })
        g = add_deviation_gains(pd.DataFrame(rows), CONFIG_COLS)
        grids.append(g)
        summaries.append(summarize(cfg, g, market.public_baseline()["jaccard"]))
        print(f"  {cfg} done ({time.time() - start:.0f}s)")

    save_csv(pd.concat(grids, ignore_index=True), out / "grid.csv")
    save_csv(pd.DataFrame(summaries), out / "summary.csv")


if __name__ == "__main__":
    main()
