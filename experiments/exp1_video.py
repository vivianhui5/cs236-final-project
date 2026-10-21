"""m=2 heatmap over phi_private. Each cell gets its own trials.

Writes results/exp1_video/{grid,summary}.csv.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from monoculture import Market, lam_grid
from monoculture.analysis import add_deviation_gains
from monoculture.io import results_dir, save_config, save_csv


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--phi-public", type=float, default=0.5)
    p.add_argument("--phi-start", type=float, default=0.9)
    p.add_argument("--phi-end", type=float, default=0.5)
    p.add_argument("--phi-step", type=float, default=0.01)
    p.add_argument("--values", default="gaussian")
    p.add_argument("--lam-step", type=float, default=0.05)
    p.add_argument("--trials", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--shared", action="store_true",
                   help="one set of trials; skills are expected normals, not redrawn")
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def phi_grid(start, end, step):
    count = int(round(abs(start - end) / step))
    return np.round(np.linspace(start, end, count + 1), 5)


def cell_seed(base, phi, lam1, lam2):
    return (
        base * 1_000_003
        + int(round(phi * 1000)) * 1_000_000
        + int(round(lam1 * 1000)) * 1_000
        + int(round(lam2 * 1000))
    ) % (2**31 - 1)


def run_phi(job):
    phi, n, k, phi_public, trials, grid, base_seed = job
    rows = []
    for lam1 in grid:
        for lam2 in grid:
            # New skills and new rankings for this weight pair. Skills are 20
            # normal draws, sorted so index 0 is the best; rankings are Mallows
            # noise around that order.
            market = Market(
                n, k, phi_public, [float(phi), float(phi)], "gaussian", trials,
                cell_seed(base_seed, phi, lam1, lam2), resample_values=True,
            )
            o = market.evaluate([lam1, lam2])
            rows.append({
                "phi_private": float(phi), "lam1": float(lam1), "lam2": float(lam2),
                "U1": o.utility[0], "U2": o.utility[1],
                "W": o.welfare, "W_se": o.welfare_se,
                "jaccard": o.jaccard,
            })
    g = add_deviation_gains(pd.DataFrame(rows), [])
    opt = g.loc[g.W.idxmax()]
    nash = g[g.is_nash]
    summary = {
        "phi_private": float(phi),
        "lam1_opt": opt.lam1, "lam2_opt": opt.lam2, "W_opt": opt.W,
        "n_nash": len(nash),
        "nash": ";".join(f"({r.lam1:g},{r.lam2:g})" for r in nash.itertuples()),
        "W_public": g[(g.lam1 == 1) & (g.lam2 == 1)].iloc[0].W,
        "W_private": g[(g.lam1 == 0) & (g.lam2 == 0)].iloc[0].W,
    }
    return g, summary


def run_shared(args):
    # Skills stay at the expected value of each rank. One set of rankings is
    # reused for every weight; private rankings are redrawn from those same
    # random numbers as phi changes.
    phis = phi_grid(args.phi_start, args.phi_end, args.phi_step)
    grid = lam_grid(args.lam_step)
    base = Market(
        args.n, args.k, args.phi_public, [float(phis[0]), float(phis[0])],
        "gaussian", args.trials, args.seed,
    )
    frames, summaries = [], []
    start = time.time()
    for phi in phis:
        market = base.with_private_phi(0, float(phi)).with_private_phi(1, float(phi))
        rows = []
        for lam1 in grid:
            for lam2 in grid:
                o = market.evaluate([lam1, lam2])
                rows.append({
                    "phi_private": float(phi), "lam1": float(lam1), "lam2": float(lam2),
                    "U1": o.utility[0], "U2": o.utility[1],
                    "W": o.welfare, "W_se": o.welfare_se,
                    "jaccard": o.jaccard,
                })
        g = add_deviation_gains(pd.DataFrame(rows), [])
        opt = g.loc[g.W.idxmax()]
        nash = g[g.is_nash]
        frames.append(g)
        summaries.append({
            "phi_private": float(phi),
            "lam1_opt": opt.lam1, "lam2_opt": opt.lam2, "W_opt": opt.W,
            "n_nash": len(nash),
            "nash": ";".join(f"({r.lam1:g},{r.lam2:g})" for r in nash.itertuples()),
            "W_public": g[(g.lam1 == 1) & (g.lam2 == 1)].iloc[0].W,
            "W_private": g[(g.lam1 == 0) & (g.lam2 == 0)].iloc[0].W,
        })
        print(f"  phi_private={phi:.2f} done ({time.time() - start:.0f}s)")
    return frames, summaries


def main():
    args = parse_args()
    if args.quick:
        args.trials, args.lam_step, args.phi_step, args.workers = 200, 0.5, 0.2, 2
    name = "exp1_video_shared" if args.shared else "exp1_video"
    out = results_dir(name)
    save_config(out, args)
    if args.shared:
        frames, summaries = run_shared(args)
        save_csv(pd.concat(frames, ignore_index=True), out / "grid.csv")
        save_csv(pd.DataFrame(summaries), out / "summary.csv")
        return

    phis = phi_grid(args.phi_start, args.phi_end, args.phi_step)
    grid = lam_grid(args.lam_step).tolist()
    jobs = [
        (phi, args.n, args.k, args.phi_public, args.trials, grid, args.seed)
        for phi in phis
    ]

    frames, summaries = [], []
    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_phi, job): job[0] for job in jobs}
        for fut in as_completed(futures):
            g, summary = fut.result()
            frames.append(g)
            summaries.append(summary)
            print(f"  phi_private={summary['phi_private']:.2f} done ({time.time() - start:.0f}s)")

    order = np.argsort([-s["phi_private"] for s in summaries])
    frames = [frames[i] for i in order]
    summaries = [summaries[i] for i in order]
    save_csv(pd.concat(frames, ignore_index=True), out / "grid.csv")
    save_csv(pd.DataFrame(summaries), out / "summary.csv")


if __name__ == "__main__":
    main()
