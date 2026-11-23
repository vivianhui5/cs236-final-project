"""m=2 heatmap over theta_private. Each cell gets its own trials.

Writes results/exp1_video/{grid,summary}.csv.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from monoculture import Market, lam_grid
from monoculture.analysis import add_deviation_gains
from monoculture.io import experiment_name, results_dir, save_config, save_csv


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--theta-public", type=float, default=1.0)
    p.add_argument("--theta-start", type=float, default=None)
    p.add_argument("--theta-end", type=float, default=None)
    p.add_argument("--theta-step", type=float, default=None)
    p.add_argument("--values", default="gaussian")
    p.add_argument("--lam-step", type=float, default=0.05)
    p.add_argument("--lam-min", type=float, default=0.0,
                   help="drop weights below this (shared mode); all-private is still scored")
    p.add_argument("--trials", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--cache-mb", type=int, default=512, help="per-market score cache")
    p.add_argument("--shared", action="store_true",
                   help="one set of trials; skills are expected normals, not redrawn")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--ranking", choices=["mallows", "rum"], default="mallows")
    p.add_argument("--name", default=None, help="results subdirectory; defaults to exp1_video[_shared][_rum]")
    return p.parse_args()


def theta_grid(start, end, step):
    count = int(round(abs(start - end) / step))
    return np.linspace(start, end, count + 1)


def default_video_thetas():
    # θ = 1/φ − 1 for φ = 0.90, 0.89, ..., 0.50. Accuracy rises from about 0.111 to 1.
    phi = np.round(np.linspace(0.9, 0.5, 41), 5)
    return 1.0 / phi - 1.0


def private_thetas(args):
    if args.theta_start is None and args.theta_end is None and args.theta_step is None:
        return default_video_thetas()
    start = (1 / 0.9 - 1) if args.theta_start is None else args.theta_start
    end = 1.0 if args.theta_end is None else args.theta_end
    step = 0.05 if args.theta_step is None else args.theta_step
    return theta_grid(start, end, step)


def cell_seed(base, theta, lam1, lam2):
    return (
        base * 1_000_003
        + int(round(theta * 100_000)) * 1_000
        + int(round(lam1 * 1000)) * 1_000
        + int(round(lam2 * 1000))
    ) % (2**31 - 1)


def run_theta(job):
    theta, n, k, theta_public, trials, grid, base_seed, ranking = job
    rows = []
    for lam1 in grid:
        for lam2 in grid:
            # New skills and new rankings for this weight pair. Skills are 20
            # normal draws, sorted so index 0 is the best; rankings are noise
            # around that order (Mallows, or Gaussian RUM).
            market = Market(
                n, k, theta_public, [float(theta), float(theta)], "gaussian", trials,
                cell_seed(base_seed, theta, lam1, lam2), resample_values=True, ranking=ranking,
            )
            o = market.evaluate([lam1, lam2])
            rows.append({
                "theta_private": float(theta), "lam1": float(lam1), "lam2": float(lam2),
                "U1": o.utility[0], "U2": o.utility[1],
                "W": o.welfare, "W_se": o.welfare_se,
                "jaccard": o.jaccard,
            })
    g = add_deviation_gains(pd.DataFrame(rows), [])
    opt = g.loc[g.W.idxmax()]
    nash = g[g.is_nash]
    summary = {
        "theta_private": float(theta),
        "lam1_opt": opt.lam1, "lam2_opt": opt.lam2, "W_opt": opt.W,
        "n_nash": len(nash),
        "nash": ";".join(f"({r.lam1:g},{r.lam2:g})" for r in nash.itertuples()),
        "W_public": g[(g.lam1 == 1) & (g.lam2 == 1)].iloc[0].W,
        "W_private": g[(g.lam1 == 0) & (g.lam2 == 0)].iloc[0].W,
    }
    return g, summary


def run_shared_theta(job):
    # Skills stay at the expected value of each rank. One set of rankings is
    # reused for every weight. Every theta builds its market from the same seed,
    # so private rankings come from the same random numbers as theta changes
    # (the same draws with_private_theta gives; tests/test_market.py checks this).
    theta, args, grid = job
    market = Market(
        args.n, args.k, args.theta_public, [float(theta), float(theta)],
        "gaussian", args.trials, args.seed, cache_mb=args.cache_mb, ranking=args.ranking,
    )
    rows = []
    for lam1 in grid:
        for lam2 in grid:
            o = market.evaluate([lam1, lam2])
            rows.append({
                "theta_private": float(theta), "lam1": float(lam1), "lam2": float(lam2),
                "U1": o.utility[0], "U2": o.utility[1],
                "W": o.welfare, "W_se": o.welfare_se,
                "jaccard": o.jaccard,
            })
    g = add_deviation_gains(pd.DataFrame(rows), [])
    opt = g.loc[g.W.idxmax()]
    nash = g[g.is_nash]
    summary = {
        "theta_private": float(theta),
        "lam1_opt": opt.lam1, "lam2_opt": opt.lam2, "W_opt": opt.W,
        "n_nash": len(nash),
        "nash": ";".join(f"({r.lam1:g},{r.lam2:g})" for r in nash.itertuples()),
        "W_public": g[(g.lam1 == 1) & (g.lam2 == 1)].iloc[0].W,
        "W_private": market.evaluate([0.0, 0.0]).welfare,
    }
    return g, summary


def run_shared(args, thetas, out):
    # Each theta is saved to out/parts/ as soon as it finishes, and thetas already
    # there are skipped, so a stopped run can be resumed by rerunning the command.
    grid = lam_grid(args.lam_step)
    grid = grid[grid >= args.lam_min - 1e-9]
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    tag = lambda t: f"theta_{float(t):.6f}"
    todo = [float(t) for t in thetas if not (parts / f"{tag(t)}_summary.csv").exists()]
    print(f"  {len(thetas) - len(todo)} theta(s) already saved, {len(todo)} to run", flush=True)
    start = time.time()
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(run_shared_theta, (t, args, grid)): t for t in todo}
        for n_done, fut in enumerate(as_completed(futures), 1):
            theta = futures[fut]
            g, summary = fut.result()
            g.to_csv(parts / f"{tag(theta)}_grid.csv", index=False)
            pd.DataFrame([summary]).to_csv(parts / f"{tag(theta)}_summary.csv", index=False)
            print(f"  theta_private={theta:.3f} done ({n_done}/{len(todo)}, "
                  f"{time.time() - start:.0f}s)", flush=True)
    frames = [pd.read_csv(parts / f"{tag(t)}_grid.csv") for t in thetas]
    summaries = [pd.read_csv(parts / f"{tag(t)}_summary.csv") for t in thetas]
    return frames, summaries


def main():
    args = parse_args()
    if args.quick:
        args.trials, args.lam_step, args.workers = 200, 0.5, 2
        args.theta_start = 1 / 0.9 - 1
        args.theta_end = 1.0
        args.theta_step = (args.theta_end - args.theta_start) / 2
    thetas = private_thetas(args)
    args.theta_private = [float(t) for t in thetas]
    name = args.name or ("exp1_video_shared" if args.shared else "exp1_video")
    if args.name is None:
        name = experiment_name(name, args.ranking)
    out = results_dir(name)
    save_config(out, args)
    if args.shared:
        frames, summaries = run_shared(args, thetas, out)
        save_csv(pd.concat(frames, ignore_index=True), out / "grid.csv")
        save_csv(pd.concat(summaries, ignore_index=True), out / "summary.csv")
        return

    grid = lam_grid(args.lam_step).tolist()
    jobs = [
        (theta, args.n, args.k, args.theta_public, args.trials, grid, args.seed, args.ranking)
        for theta in thetas
    ]

    frames, summaries = [], []
    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_theta, job): job[0] for job in jobs}
        for fut in as_completed(futures):
            g, summary = fut.result()
            frames.append(g)
            summaries.append(summary)
            print(f"  theta_private={summary['theta_private']:.3f} done ({time.time() - start:.0f}s)")

    order = np.argsort([s["theta_private"] for s in summaries])
    frames = [frames[i] for i in order]
    summaries = [summaries[i] for i in order]
    save_csv(pd.concat(frames, ignore_index=True), out / "grid.csv")
    save_csv(pd.DataFrame(summaries), out / "summary.csv")


if __name__ == "__main__":
    main()
