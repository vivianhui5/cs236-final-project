"""K&R fig 3. Each firm plays public (lam=1, A) or private (lam=0, H)."""

import argparse
import time

import numpy as np
import pandas as pd

from monoculture import Market
from monoculture.exact import ranking_stats, utilities_from_stats
from monoculture.io import experiment_name, results_dir, save_config, save_csv
from monoculture.values import distribution_scale, expected_order_statistics


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--theta-max", type=float, default=4.0)
    p.add_argument("--grid", type=int, default=None, help="steps from 0 to theta-max (default 100 exact, 40 mc)")
    p.add_argument("--values", default="uniform")
    p.add_argument("--method", choices=["exact", "mc"], default="exact")
    p.add_argument("--trials", type=int, default=100_000, help="mc only")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ranking", choices=["mallows", "rum"], default="mallows")
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def exact_utilities(args, thetas):
    values = expected_order_statistics(args.values, args.n)
    scale = distribution_scale(args.values) if args.ranking == "rum" else None
    stats = [ranking_stats(values, t, args.ranking, scale) for t in thetas]
    for i, theta_h in enumerate(thetas):
        for j, theta_a in enumerate(thetas):
            yield theta_h, theta_a, utilities_from_stats(stats[j], stats[i])


def mc_utilities(args, thetas):
    start = time.time()
    for theta_h in thetas:
        for theta_a in thetas:
            market = Market(
                args.n, 1, theta_a, [theta_h, theta_h], args.values, args.trials, args.seed,
                ranking=args.ranking,
            )
            aa, hh = market.evaluate([1, 1]), market.evaluate([0, 0])
            ah, ha = market.evaluate([1, 0]), market.evaluate([0, 1])
            # average the two seats so u(A, H) doesn't depend on who is firm 0
            yield theta_h, theta_a, dict(
                u_AA=aa.utility.mean(), u_HH=hh.utility.mean(),
                u_AH=(ah.utility[0] + ha.utility[1]) / 2,
                u_HA=(ha.utility[0] + ah.utility[1]) / 2,
            )
        print(f"  theta_H={theta_h:.2f} done ({time.time() - start:.0f}s)")


def main():
    args = parse_args()
    if args.grid is None:
        args.grid = 100 if args.method == "exact" else 40
    if args.quick:
        args.grid, args.trials = 10, 5_000
    out = results_dir(experiment_name("exp0_replicate_kr", args.ranking))
    save_config(out, args)

    thetas = np.linspace(0, args.theta_max, args.grid + 1)
    source = exact_utilities if args.method == "exact" else mc_utilities
    rows = []
    for theta_h, theta_a, u in source(args, thetas):
        w_aa, w_hh, w_ah = 2 * u["u_AA"], 2 * u["u_HH"], u["u_AH"] + u["u_HA"]
        aa_eq, hh_eq = u["u_AA"] >= u["u_HA"], u["u_HH"] >= u["u_AH"]
        region = {(True, False): "AA", (False, True): "HH", (True, True): "AA+HH"}.get((aa_eq, hh_eq), "AH")
        rows.append(dict(
            theta_h=theta_h, theta_a=theta_a, **u,
            W_AA=w_aa, W_HH=w_hh, W_AH=w_ah,
            AA_is_eq=aa_eq, HH_is_eq=hh_eq, region=region,
            monoculture_harm=bool(aa_eq and w_aa < w_hh),
        ))
    save_csv(pd.DataFrame(rows), out / "equilibria.csv")


if __name__ == "__main__":
    main()
