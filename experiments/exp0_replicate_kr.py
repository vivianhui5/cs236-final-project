"""K&R fig 3. Each firm plays public (lam=1, A) or private (lam=0, H)."""

import argparse
import time

import numpy as np
import pandas as pd

from monoculture import Market
from monoculture.io import results_dir, save_config, save_csv
from monoculture.mallows import phi_from_kr_theta


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--theta-max", type=float, default=4.0)
    p.add_argument("--grid", type=int, default=40)
    p.add_argument("--values", default="uniform")
    p.add_argument("--trials", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.quick:
        args.grid, args.trials = 10, 5_000
    out = results_dir("exp0_replicate_kr")
    save_config(out, args)

    thetas = np.linspace(args.theta_max / args.grid, args.theta_max, args.grid)
    rows = []
    start = time.time()
    for theta_h in thetas:
        for theta_a in thetas:
            phi_a, phi_h = phi_from_kr_theta([theta_a, theta_h])
            market = Market(args.n, 1, phi_a, [phi_h, phi_h], args.values, args.trials, args.seed)
            aa, hh = market.evaluate([1, 1]), market.evaluate([0, 0])
            ah, ha = market.evaluate([1, 0]), market.evaluate([0, 1])
            # average the two seats so u(A, H) doesn't depend on who is firm 0
            u_aa, u_hh = aa.utility.mean(), hh.utility.mean()
            u_ah = (ah.utility[0] + ha.utility[1]) / 2
            u_ha = (ha.utility[0] + ah.utility[1]) / 2
            aa_eq, hh_eq = u_aa >= u_ha, u_hh >= u_ah
            region = {(True, False): "AA", (False, True): "HH", (True, True): "AA+HH"}.get(
                (aa_eq, hh_eq), "AH"
            )
            rows.append(
                dict(
                    theta_h=theta_h, theta_a=theta_a, phi_h=phi_h, phi_a=phi_a,
                    u_AA=u_aa, u_AH=u_ah, u_HA=u_ha, u_HH=u_hh,
                    W_AA=aa.welfare, W_HH=hh.welfare, W_AH=ah.welfare,
                    AA_is_eq=aa_eq, HH_is_eq=hh_eq, region=region,
                    monoculture_harm=bool(aa_eq and aa.welfare < hh.welfare),
                )
            )
        print(f"  theta_H={theta_h:.2f} done ({time.time() - start:.0f}s)")
    save_csv(pd.DataFrame(rows), out / "equilibria.csv")


if __name__ == "__main__":
    main()
