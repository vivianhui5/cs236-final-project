"""m=2, exact lambda actions. Sweep theta_private. Writes results/exp1_exact/{grid,summary}.csv."""

import argparse
import itertools
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from monoculture import Market, lam_actions, lam_breakpoints, lam_cell
from monoculture.analysis import add_deviation_gains
from monoculture.io import results_dir, save_config, save_csv

CONFIG_COLS = ["values", "k", "theta_public", "theta_private"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--theta-public", type=float, default=1.0)
    p.add_argument("--theta-private-min", type=float, default=0.5)
    p.add_argument("--theta-private-max", type=float, default=1.0)
    p.add_argument("--theta-private-step", type=float, default=0.01)
    p.add_argument("--values", default="gaussian")
    p.add_argument("--no-ties", action="store_true", help="interval midpoints only")
    p.add_argument("--trials", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default="exp1_exact")
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def theta_levels(lo, hi, step):
    count = int(round((hi - lo) / step))
    return np.round(lo + step * np.arange(count + 1), 9)


def run_config(job):
    args, theta_p, part = job
    if part.exists():
        return theta_p, 0.0, True
    t0 = time.time()
    acts = lam_actions(args.n, ties=not args.no_ties)
    ties = set(lam_breakpoints(args.n).tolist())
    cfg = dict(values=args.values, k=args.k, theta_public=args.theta_public, theta_private=theta_p)
    market = Market(args.n, args.k, args.theta_public, [theta_p, theta_p], args.values,
                    args.trials, args.seed)
    cols = {c: [] for c in ["lam1", "lam2", "U1", "U2", "U1_se", "U2_se", "W", "W_se",
                            "efficiency", "overlap", "jaccard", "jaccard_se"]}
    for lam1, lam2 in itertools.product(acts, acts):
        o = market.evaluate([lam1, lam2])
        for c, v in zip(cols, [lam1, lam2, o.utility[0], o.utility[1], o.utility_se[0],
                               o.utility_se[1], o.welfare, o.welfare_se, o.efficiency,
                               o.overlap, o.jaccard, o.jaccard_se]):
            cols[c].append(float(v))
    g = pd.DataFrame(cols)
    for c, v in cfg.items():
        g.insert(0, c, v)
    g["lam1_tie"] = g.lam1.isin(ties)
    g["lam2_tie"] = g.lam2.isin(ties)
    g["jaccard_public_topk"] = market.public_baseline()["jaccard"]
    tmp = part.with_suffix(".tmp")
    g.to_csv(tmp, index=False)
    os.replace(tmp, part)
    return theta_p, time.time() - t0, False


def summarize(n, g, label):
    at = lambda l1, l2: g[(g.lam1 == l1) & (g.lam2 == l2)].iloc[0]
    pub, priv = at(1.0, 1.0), at(0.0, 0.0)
    opt = g.loc[g.W.idxmax()]
    sym = g[g.lam1 == g.lam2]
    sym_opt = sym.loc[sym.W.idxmax()]
    nash = g[g.is_nash]
    best_j = g.loc[g.jaccard.idxmax()]
    lo1, hi1, _ = lam_cell(n, opt.lam1)
    lo2, hi2, _ = lam_cell(n, opt.lam2)
    return {
        "actions": label,
        "W_public": pub.W, "W_private": priv.W, "W_se": pub.W_se,
        "lam1_opt": opt.lam1, "lam2_opt": opt.lam2, "W_opt": opt.W,
        "lam1_opt_lo": lo1, "lam1_opt_hi": hi1, "lam2_opt_lo": lo2, "lam2_opt_hi": hi2,
        "opt_is_tie": bool(opt.lam1_tie or opt.lam2_tie),
        "opt_minus_public": opt.W - pub.W,
        "opt_beats_both": opt.W > max(pub.W, priv.W),
        "opt_is_nash": bool(opt.is_nash),
        "opt_max_deviation_gain": max(opt.gain1, opt.gain2),
        "lam_sym_opt": sym_opt.lam1, "W_sym_opt": sym_opt.W,
        "n_nash": len(nash),
        "nash_profiles": ";".join(f"({r.lam1:.6g},{r.lam2:.6g})" for r in nash.itertuples()),
        "W_nash_mean": nash.W.mean() if len(nash) else float("nan"),
        "public_nash": bool(pub.is_nash),
        "jaccard_public_topk": g.jaccard_public_topk.iloc[0],
        "jaccard_all_public": pub.jaccard, "jaccard_all_private": priv.jaccard,
        "jaccard_at_opt": opt.jaccard,
        "jaccard_max": best_j.jaccard, "lam1_jaccard_max": best_j.lam1, "lam2_jaccard_max": best_j.lam2,
    }


def main():
    args = parse_args()
    if args.quick:
        args.trials, args.theta_private_step, args.out = 1_000, 0.25, args.out + "_quick"
    out = results_dir(args.out)
    parts = out / "parts"
    parts.mkdir(exist_ok=True)
    save_config(out, args)
    thetas = theta_levels(args.theta_private_min, args.theta_private_max, args.theta_private_step)
    n_act = len(lam_actions(args.n, ties=not args.no_ties))
    print(f"{len(thetas)} theta_private levels, {n_act} actions, {n_act ** 2} profiles each, "
          f"{args.workers} workers", flush=True)

    jobs = [(args, float(t), parts / f"theta_{t:.4f}.csv") for t in thetas]
    start = time.time()
    with Pool(args.workers) as pool:
        for i, (t, secs, cached) in enumerate(pool.imap_unordered(run_config, jobs), 1):
            note = "cached" if cached else f"{secs:.0f}s"
            print(f"[{i}/{len(jobs)}] theta_private={t:.2f} done ({note}), "
                  f"elapsed {time.time() - start:.0f}s", flush=True)

    grids, summaries = [], []
    for _, t, part in jobs:
        g = add_deviation_gains(pd.read_csv(part), CONFIG_COLS)
        grids.append(g)
        cfg = {c: g[c].iloc[0] for c in CONFIG_COLS}
        summaries.append({**cfg, **summarize(args.n, g, "all")})
        if not args.no_ties:
            sub = g[~g.lam1_tie & ~g.lam2_tie].drop(columns=["gain1", "gain2", "is_nash"])
            summaries.append({**cfg, **summarize(args.n, add_deviation_gains(sub, CONFIG_COLS),
                                                 "intervals")})
    save_csv(pd.concat(grids, ignore_index=True), out / "grid.csv")
    save_csv(pd.DataFrame(summaries), out / "summary.csv")
    print(f"done in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.exit(main())
