"""exp2: m firms share one lambda. The pool grows with m so a fixed fraction is hired.

For each config: W and recall at every shared lambda action, then a search for a symmetric
Nash equilibrium by bisection on the sign of BR(lam) - lam. BR(lam) is the best action for
one firm when the other m-1 firms play lam, with that firm's utility averaged over which
seat deviates. A shared lambda is exact Nash when no deviation gains (beyond 1e-12 rounding).
The bisection stops at the first exact Nash. If it ends without one, the highest-welfare
epsilon-Nash among the probed weights is reported instead: the best deviation gains no more
than one standard error of that gain. nash_kind says which. Deviations at lam_opt and lam = 1
are always checked. Every sweep and best response is split into chunks across all workers.

n = m*k / hire_fraction (default 0.2) and output goes to results/exp2/. --fixed-n N uses
the same pool size N for every m instead and writes results/exp2_fixed_n/.

Writes results/<out>/{sweep,probes,summary}.csv. Each config's sweep, each best response,
and each finished config are saved in parts/, so a killed run resumes where it stopped.
"""

import argparse
import itertools
import os
import pickle
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from monoculture import Market, lam_actions, lam_cell
from monoculture.io import floats, ints, results_dir, save_config, save_csv

_ARGS = None
_MARKET = {}  # at most one market per worker, built on demand


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hire-fraction", type=float, default=0.2, help="pool size n = m*k / f")
    p.add_argument("--fixed-n", type=int, default=None,
                   help="use this pool size for every config instead of a fixed hire fraction")
    p.add_argument("--ms", type=ints, default="1,2,3,4,6,8")
    p.add_argument("--ks", type=ints, default="1")
    p.add_argument("--theta-public", type=float, default=1.0)
    p.add_argument("--theta-private", type=floats, default="0.5")
    p.add_argument("--values", default="gaussian")
    p.add_argument("--no-ties", action="store_true", help="interval midpoints only")
    p.add_argument("--trials", type=int, default=5_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--chunks-per-worker", type=int, default=3)
    p.add_argument("--cache-mb", type=int, default=64)
    p.add_argument("--out", default=None)
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def pool_size(args, m, k):
    if args.fixed_n is not None:
        return args.fixed_n
    n = m * k / args.hire_fraction
    if not np.isclose(n, round(n)):
        raise SystemExit(f"hire fraction {args.hire_fraction} gives a noninteger pool for m={m}, k={k}")
    return int(round(n))


def build_market(args, key, cache_mb):
    m, k, theta_p, n = key
    return Market(n, k, args.theta_public, [theta_p] * m, args.values, args.trials, args.seed,
                  cache_mb=cache_mb)


def _init(args):
    global _ARGS
    _ARGS = args


def deviant_utility(market, x, lam_shared):
    # Per-trial utility of one firm playing x while the other m-1 play lam_shared,
    # averaged over which of the m seats deviates (the firms are identical in expectation).
    m = market.m
    total = 0.0
    for j in range(m):
        lams = [lam_shared] * m
        lams[j] = x
        total = total + market.trial_outcomes(lams)[0][:, j]
    return total / m


def _work(task):
    # mode "sweep": metrics with every firm at each lambda in cand.
    # mode "br": seat-averaged deviant utility at each lambda in cand, others at lam_shared.
    #   Returns the mean for every candidate, this chunk's best candidate, and the SE of its
    #   per-trial gain over staying at lam_shared.
    key, mode, lam_shared, cand = task
    if key not in _MARKET:
        _MARKET.clear()
        _MARKET[key] = build_market(_ARGS, key, _ARGS.cache_mb)
    market = _MARKET[key]
    if mode == "sweep":
        out = []
        for x in cand:
            o = market.evaluate(float(x))
            out.append({"lam": float(x), "W": o.welfare, "W_se": o.welfare_se,
                        "efficiency": o.efficiency, "U_mean": float(o.utility.mean()),
                        "overlap": o.overlap, "recall": o.recall, "recall_se": o.recall_se})
        return out
    stay = market.trial_outcomes(lam_shared)[0].mean(axis=1)  # every firm at lam_shared
    per_trial = [deviant_utility(market, float(x), lam_shared) for x in cand]
    means = np.array([u.mean() for u in per_trial])
    b = int(np.argmax(means))
    diff = per_trial[b] - stay
    return means, b, float(diff.std(ddof=1) / np.sqrt(len(diff)))


def is_exact_nash(p):
    # The best response is the shared lambda itself, or no better than it up to rounding.
    # "Stay" (from the sweep) and "deviate to the same lambda" (from the best response) are
    # averaged in different orders, so their difference is ~1e-17, not exactly 0.
    return p["br_lam"] == p["lam"] or p["deviation_gain"] <= 1e-12


def is_eps_nash(p):
    # No deviation gains more than one standard error of that gain.
    return is_exact_nash(p) or p["deviation_gain"] <= p["deviation_gain_se"]


def atomic_pickle(obj, path):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def run_config(pool, args, key, part, n_chunks, log):
    m, k, theta_p, n = key
    t0 = time.time()
    acts = lam_actions(n, ties=not args.no_ties)
    chunks = [c for c in np.array_split(acts, min(n_chunks, len(acts))) if len(c)]
    cfg = dict(values=args.values, m=m, k=k, n=n, theta_public=args.theta_public,
               theta_private=theta_p)
    if args.fixed_n is None:
        cfg["hire_fraction"] = args.hire_fraction
    public = Market(n, k, args.theta_public, [theta_p] * m, args.values, args.trials,
                    args.seed, cache_mb=8).public_baseline()

    sweep_file = part.with_suffix(".sweep.pkl")
    if sweep_file.exists():
        s = pd.read_pickle(sweep_file)
    else:
        rows = [r for c in pool.map(_work, [(key, "sweep", None, c) for c in chunks]) for r in c]
        s = pd.DataFrame(rows)
        for c, v in reversed(list(cfg.items())):
            s.insert(0, c, v)
        s["recall_public_topk"] = public["recall"]
        atomic_pickle(s, sweep_file)
    log(f"  m={m} k={k} theta={theta_p:g} n={n}: sweep of {len(acts)} actions done")

    # Best responses are the slow part; keep each one so a restart does not redo it.
    probe_file = part.with_suffix(".probes.pkl")
    probes = pickle.load(open(probe_file, "rb")) if probe_file.exists() else {}

    def probe(i, why):
        lam = float(acts[i])
        if lam not in probes:
            res = pool.map(_work, [(key, "br", lam, c) for c in chunks])
            u = np.concatenate([r[0] for r in res])
            b = int(np.argmax(u))  # first maximum: ties break toward the lower lambda
            # The chunk holding the overall best also holds the SE of its gain.
            starts = np.cumsum([0] + [len(r[0]) for r in res])
            c = int(np.searchsorted(starts, b, side="right") - 1)
            gain_se = res[c][2]
            u_self = float(s.U_mean.iloc[i])
            gain = float(u[b]) - u_self
            probes[lam] = {"lam": lam, "br_lam": float(acts[b]), "br_u": float(u[b]),
                           "u_self": u_self, "deviation_gain": gain, "deviation_gain_se": gain_se,
                           "why": why}
            atomic_pickle(probes, probe_file)
        return probes[lam]

    exact, eps = is_exact_nash, is_eps_nash

    i_opt = int(s.W.idxmax())
    p_opt = probe(i_opt, "lam_opt")
    probe(len(acts) - 1, "public")

    # Bisection for an exact symmetric Nash on action indices.
    # Virtual ends: BR(lam) >= lam below index 0, <= above the last.
    lo, hi = -1, len(acts)
    nash_i, kind = None, "none"
    if exact(p_opt):
        nash_i, kind = i_opt, "exact"
    else:
        lo, hi = (i_opt, hi) if p_opt["br_lam"] > p_opt["lam"] else (lo, i_opt)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            p = probe(mid, "bisection")
            if exact(p):
                nash_i, kind = mid, "exact"
                break
            lo, hi = (mid, hi) if p["br_lam"] > p["lam"] else (lo, mid)
    # Report the highest-welfare symmetric Nash among the probes (several neighbors can be Nash),
    # exact if any probe is exact, else epsilon.
    index = {float(a): i for i, a in enumerate(acts)}
    for test, name in ((exact, "exact"), (eps, "epsilon")):
        cand = [index[lam] for lam, p in probes.items() if test(p)]
        if cand:
            nash_i, kind = max(cand, key=lambda i: s.W.iloc[i]), name
            break

    pr = pd.DataFrame(list(probes.values()))
    pr["is_exact_nash"] = [exact(p) for p in probes.values()]
    pr["is_eps_nash"] = [eps(p) for p in probes.values()]
    for c, v in reversed(list(cfg.items())):
        pr.insert(0, c, v)
    pub, priv, opt = s.iloc[-1], s.iloc[0], s.iloc[i_opt]
    lo_opt, hi_opt, _ = lam_cell(n, opt.lam)
    summary = {
        **cfg,
        "W_public": pub.W, "W_private": priv.W, "W_se": pub.W_se,
        "lam_opt": opt.lam, "lam_opt_lo": lo_opt, "lam_opt_hi": hi_opt,
        "W_opt": opt.W, "efficiency_opt": opt.efficiency,
        "opt_beats_both": opt.W > max(pub.W, priv.W),
        "opt_is_symmetric_nash": exact(p_opt),
        "opt_deviation_gain": p_opt["deviation_gain"], "opt_br_lam": p_opt["br_lam"],
        "public_is_symmetric_nash": exact(probes[1.0]),
        "public_br_lam": probes[1.0]["br_lam"],
        "public_deviation_gain": probes[1.0]["deviation_gain"],
        "nash_kind": kind,
        "lam_nash": float(acts[nash_i]) if nash_i is not None else float("nan"),
        "W_nash": float(s.W.iloc[nash_i]) if nash_i is not None else float("nan"),
        # Without an exact equilibrium, BR jumps over lam between these two adjacent actions.
        "bracket_lo": float(acts[lo]) if kind != "exact" and lo >= 0 else float("nan"),
        "bracket_hi": float(acts[hi]) if kind != "exact" and hi < len(acts) else float("nan"),
        "n_br_probes": len(probes),
        "recall_public_topk": public["recall"],
        "recall_all_public": pub.recall, "recall_all_private": priv.recall,
        "recall_at_opt": opt.recall,
        "recall_max": s.recall.max(), "lam_recall_max": s.lam.iloc[int(s.recall.idxmax())],
    }
    atomic_pickle({"sweep": s, "probes": pr, "summary": summary}, part)
    note = f"{kind} Nash lam={summary['lam_nash']:.4f}" if nash_i is not None else \
        f"no symmetric Nash (BR jumps over [{summary['bracket_lo']:.4f}, {summary['bracket_hi']:.4f}])"
    log(f"CONFIG DONE m={m} k={k} theta={theta_p:g} n={n}: lam_opt={opt.lam:.4f}, {note}, "
        f"{len(probes)} best responses ({time.time() - t0:.0f}s)")


def main():
    args = parse_args()
    if args.out is None:
        args.out = "exp2" if args.fixed_n is None else "exp2_fixed_n"
    if args.quick:
        args.trials, args.ms, args.out = 1_000, [1, 2, 4], args.out + "_quick"
    out = results_dir(args.out)
    parts = out / "parts"
    parts.mkdir(exist_ok=True)
    save_config(out, args)
    start = time.time()

    def log(msg):
        print(f"[{time.time() - start:6.0f}s] {msg}", flush=True)

    keys = []
    for m, k, t in itertools.product(args.ms, args.ks, args.theta_private):
        n = pool_size(args, m, k)
        if m * k <= n:
            keys.append((m, k, t, n))
    keys.sort(key=lambda key: -key[3] * key[0])  # biggest first
    log(f"{len(keys)} configs, {args.workers} workers")

    with Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
        for key in keys:
            m, k, t, n = key
            part = parts / f"m{m}_k{k}_t{t:g}.pkl"
            if part.exists():
                log(f"skip m={m} k={k} theta={t:g} (already done)")
                continue
            run_config(pool, args, key, part, args.workers * args.chunks_per_worker, log)

    res = [pickle.load(open(parts / f"m{m}_k{k}_t{t:g}.pkl", "rb")) for m, k, t, _ in keys]
    save_csv(pd.concat([r["sweep"] for r in res], ignore_index=True), out / "sweep.csv")
    save_csv(pd.concat([r["probes"] for r in res], ignore_index=True), out / "probes.csv")
    save_csv(pd.DataFrame([r["summary"] for r in res]), out / "summary.csv")
    log("ALL DONE")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
