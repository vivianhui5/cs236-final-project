"""Experiment 1: two decision makers blending public and private rankings.

For m = 2, sweep every (lam1, lam2) on a grid, for several public/private
accuracies, hires-per-DM k, and candidate value distributions. lam is the
weight on the PUBLIC ranking (lam = 1: all public, lam = 0: all private).

Outputs (results/exp1_two_dms/):
  grid.csv     one row per (config, lam1, lam2): utilities, welfare, recovery,
               and each DM's gain from deviating (is_nash marks grid equilibria)
  summary.csv  one row per config: W(all public), W(all private), welfare-optimal
               profile, symmetric optimum, Nash equilibria, recovery vs. public top-mk
"""

import argparse
import itertools
import time

import pandas as pd

from monoculture import Market, lam_grid
from monoculture.analysis import add_deviation_gains
from monoculture.io import floats, ints, results_dir, save_config, save_csv, strs

CONFIG_COLS = ["values", "k", "phi_public", "phi_private"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--ks", type=ints, default="1,3")
    p.add_argument("--phi-public", type=floats, default="0.5,0.7")
    p.add_argument("--phi-private", type=floats, default="0.6,0.7,0.8,0.9")
    p.add_argument("--values", type=strs, default="uniform,exponential")
    p.add_argument("--lam-step", type=float, default=0.05)
    p.add_argument("--trials", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-private-better", action="store_true",
                   help="also run configs with phi_private <= phi_public")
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
        args.trials, args.lam_step, args.ks, args.values = 2_000, 0.25, [1], ["uniform"]
    out = results_dir("exp1_two_dms")
    save_config(out, args)
    grid = lam_grid(args.lam_step)

    grids, summaries = [], []
    start = time.time()
    for values, k, phi_a, phi_p in itertools.product(args.values, args.ks, args.phi_public, args.phi_private):
        if phi_p <= phi_a and not args.allow_private_better:
            continue
        cfg = dict(values=values, k=k, phi_public=phi_a, phi_private=phi_p)
        market = Market(args.n, k, phi_a, [phi_p, phi_p], values, args.trials, args.seed)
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
