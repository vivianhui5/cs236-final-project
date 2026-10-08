"""Experiment 3: one inaccurate decision maker among m.

Decision maker p (index 0) has a much noisier private ranking (phi_noisy) than
the other m - 1 (phi_base). We compare two weighting schemes:

  equal           every DM uses the same lam (swept over --equal-lams)
  accuracy_aware  each DM plays its own best response; we run best-response
                  dynamics on the lam grid starting from all-public (lam = 1)

Each scheme is run in two coupled markets: "with_p" (p is noisy) and
"replaced" (p's private ranking regenerated at phi_base from the same random
draws). Delta_p = J(replaced) - J(with_p): how much the noisy DM hurts
recovery of the true top-mk.

Outputs (results/exp3_heterogeneous/):
  results.csv  one row per (m, phi_noisy, scheme, lam, market)
  deltas.csv   one row per (m, phi_noisy, scheme, lam) with Delta_p and welfare change
"""

import argparse
import itertools
import time

import numpy as np
import pandas as pd

from monoculture import Market, best_response_dynamics, lam_grid
from monoculture.io import floats, ints, results_dir, save_config, save_csv

P = 0  # index of the noisy decision maker


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--ms", type=ints, default="2,3,4,6,8")
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--phi-public", type=float, default=0.7)
    p.add_argument("--phi-base", type=float, default=0.8)
    p.add_argument("--phi-noisy", type=floats, default="0.95")
    p.add_argument("--equal-lams", type=floats, default="0,0.25,0.5,0.75,1")
    p.add_argument("--values", default="uniform")
    p.add_argument("--lam-step", type=float, default=0.05)
    p.add_argument("--max-rounds", type=int, default=10)
    p.add_argument("--trials", type=int, default=5_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def describe(market: Market, lams, cfg: dict, scheme: str, lam_label, which: str, converged=True) -> dict:
    o = market.evaluate(lams)
    others = np.arange(market.m) != P
    return {
        **cfg, "scheme": scheme, "lam": lam_label, "market": which,
        "lam_p": lams[P], "lam_others_mean": float(np.mean(np.array(lams)[others])),
        "lams": ";".join(f"{x:g}" for x in lams), "converged": converged,
        "W": o.welfare, "W_se": o.welfare_se, "efficiency": o.efficiency,
        "U_p": o.utility[P], "U_others_mean": float(o.utility[others].mean()),
        "overlap": o.overlap, "jaccard": o.jaccard, "jaccard_se": o.jaccard_se,
        "jaccard_public_topk": market.public_baseline()["jaccard"],
    }


def main():
    args = parse_args()
    if args.quick:
        args.trials, args.lam_step, args.ms, args.max_rounds = 1_000, 0.25, [2, 4], 4
    out = results_dir("exp3_heterogeneous")
    save_config(out, args)
    grid = lam_grid(args.lam_step)

    rows = []
    start = time.time()
    for m, phi_noisy in itertools.product(args.ms, args.phi_noisy):
        if m * args.k > args.n:
            continue
        cfg = dict(m=m, k=args.k, phi_public=args.phi_public, phi_base=args.phi_base, phi_noisy=phi_noisy)
        markets = {
            "with_p": Market(args.n, args.k, args.phi_public, [phi_noisy] + [args.phi_base] * (m - 1),
                             args.values, args.trials, args.seed),
        }
        markets["replaced"] = markets["with_p"].with_private_phi(P, args.phi_base)

        for which, market in markets.items():
            for lam in args.equal_lams:
                rows.append(describe(market, [lam] * m, cfg, "equal", f"{lam:g}", which))
            lams, converged, _ = best_response_dynamics(market, [1.0] * m, grid, args.max_rounds)
            rows.append(describe(market, lams, cfg, "accuracy_aware", "BR", which, converged))
        print(f"  m={m}, phi_noisy={phi_noisy} done ({time.time() - start:.0f}s)")

    results = pd.DataFrame(rows)
    save_csv(results, out / "results.csv")

    keys = ["m", "k", "phi_public", "phi_base", "phi_noisy", "scheme", "lam"]
    wide = results.pivot_table(index=keys, columns="market",
                               values=["jaccard", "W", "efficiency", "U_others_mean"], aggfunc="first")
    deltas = pd.DataFrame({
        "jaccard_with_p": wide[("jaccard", "with_p")],
        "jaccard_replaced": wide[("jaccard", "replaced")],
        "delta_p": wide[("jaccard", "replaced")] - wide[("jaccard", "with_p")],
        "W_with_p": wide[("W", "with_p")],
        "W_replaced": wide[("W", "replaced")],
        "delta_W": wide[("W", "replaced")] - wide[("W", "with_p")],
        "delta_U_others": wide[("U_others_mean", "replaced")] - wide[("U_others_mean", "with_p")],
    }).reset_index()
    save_csv(deltas, out / "deltas.csv")


if __name__ == "__main__":
    main()
