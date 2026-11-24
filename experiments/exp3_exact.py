"""One noisy firm, exact lambda actions. Each best response is split across workers.

Writes results/exp3_exact/{results,deltas,trace}.csv. Progress is checkpointed in
results/<out>/runs/ after every firm's best response, so a killed run resumes where
it stopped. Pass --fresh to discard the checkpoints and start over.
"""

import argparse
import itertools
import os
import pickle
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from monoculture import Market, lam_actions
from monoculture.io import floats, ints, results_dir, save_config, save_csv

P = 0
_ARGS = None
_MARKET = {}  # at most one market per worker, built on demand


def describe(market, lams, cfg, scheme, lam_label, which, converged=True):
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


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--ms", type=ints, default="2,3,4,6,8")
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--theta-public", type=float, default=1.0)
    p.add_argument("--theta-base", type=float, default=0.25)
    p.add_argument("--theta-noisy", type=floats, default="0.05")
    p.add_argument("--equal-lams", type=floats, default="0,0.25,0.5,0.75,1")
    p.add_argument("--values", default="gaussian")
    p.add_argument("--no-ties", action="store_true", help="interval midpoints only")
    p.add_argument("--max-rounds", type=int, default=10)
    p.add_argument("--trials", type=int, default=5_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--chunks-per-worker", type=int, default=4)
    p.add_argument("--out", default="exp3_exact")
    p.add_argument("--fresh", action="store_true", help="ignore and delete saved checkpoints")
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def run_keys(args):
    return [(m, t, which) for m, t in itertools.product(args.ms, args.theta_noisy)
            if m * args.k <= args.n for which in ("with_p", "replaced")]


def build_market(args, key, cache_mb=512):
    m, theta_noisy, which = key
    market = Market(args.n, args.k, args.theta_public, [theta_noisy] + [args.theta_base] * (m - 1),
                    args.values, args.trials, args.seed, cache_mb=cache_mb)
    return market if which == "with_p" else market.with_private_theta(P, args.theta_base)


def _init(args):
    global _ARGS
    _ARGS = args


def _sweep(task):
    key, lams, j, cand = task
    if key not in _MARKET:
        _MARKET.clear()  # drop the previous run's market before building the next one
        _MARKET[key] = build_market(_ARGS, key, cache_mb=64)
    market = _MARKET[key]
    market._cache = {}
    market._cache_budget = 64 * 2**20
    lams = list(lams)
    out = []
    for lam in cand:
        lams[j] = float(lam)
        out.append(market.evaluate(lams).utility[j])
    return out


def best_response(pool, key, lams, j, acts, n_chunks):
    chunks = np.array_split(acts, n_chunks)
    parts = pool.map(_sweep, [(key, tuple(lams), j, c) for c in chunks])
    u = np.concatenate(parts)
    i = int(np.argmax(u))  # first maximum, so utility ties break toward the lower lambda
    return float(acts[i]), float(u[i])


def ckpt_path(runs, key):
    m, t, which = key
    return runs / f"{which}_m{m}_t{t:g}.pkl"


def save_ckpt(path, state):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(state, f)
    os.replace(tmp, path)  # atomic, so a kill mid-write never leaves a broken checkpoint


def load_ckpt(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def seed_from_csv(out, runs, keys, log):
    # Import runs that finished before checkpoints existed, from the saved results/trace CSVs.
    res, tr = out / "results.csv", out / "trace.csv"
    if not res.exists():
        return
    results = pd.read_csv(res)
    trace = pd.read_csv(tr) if tr.exists() else None
    for key in keys:
        path = ckpt_path(runs, key)
        if path.exists():
            continue
        m, t, which = key
        sel = (results.m == m) & np.isclose(results.theta_noisy, t) & (results.market == which)
        if not (sel & (results.scheme == "accuracy_aware")).any():
            continue
        tr_rows = []
        if trace is not None:
            tsel = (trace.m == m) & np.isclose(trace.theta_noisy, t) & (trace.market == which)
            tr_rows = trace[tsel].to_dict("records")
        save_ckpt(path, {"done": True, "rows": results[sel].to_dict("records"), "trace": tr_rows})
        log(f"imported finished run {which} m={m} from results.csv")


def write_outputs(out, runs, keys):
    # results.csv holds finished runs; trace.csv also shows rounds of an unfinished run.
    rows, trace = [], []
    for key in keys:
        path = ckpt_path(runs, key)
        if path.exists():
            st = load_ckpt(path)
            rows += st["rows"] if st["done"] else []
            trace += st["trace"]
    if rows:
        save_csv(pd.DataFrame(rows), out / "results.csv")
    if trace:
        save_csv(pd.DataFrame(trace), out / "trace.csv")
    return rows


def dynamics(pool, market, key, acts, n_chunks, max_rounds, log, st, save):
    # st holds lams, the round, the next firm to move, and the moves so far this round.
    # It is saved after every firm, so a restart continues mid-round with identical results.
    lams = st["lams"]
    while st["round"] <= max_rounds:
        rnd = st["round"]
        for j in range(st["j"], market.m):
            current = market.evaluate(lams).utility[j]
            lam_star, u_star = best_response(pool, key, lams, j, acts, n_chunks)
            if u_star > current and lam_star != lams[j]:
                lams[j] = lam_star
                st["moved"] += 1
            st["j"] = j + 1
            save()
        moved = st["moved"]
        st["trace"].append({"m": key[0], "theta_noisy": key[1], "market": key[2], "round": rnd,
                            "moved": moved, "lams": ";".join(f"{x:.6g}" for x in lams)})
        log(f"    {key[2]} m={key[0]} round {rnd}: {moved} firm(s) moved, lam_0={lams[0]:.4f}")
        st.update(round=rnd + 1, j=0, moved=0)
        save()
        if moved == 0:
            return lams, True, rnd
    return lams, False, max_rounds


def main():
    args = parse_args()
    if args.quick:
        args.trials, args.ms, args.max_rounds, args.n, args.out = 1_000, [2, 4], 4, 20, args.out + "_quick"
    out = results_dir(args.out)
    runs = out / "runs"
    runs.mkdir(exist_ok=True)
    if args.fresh:
        # Remove the old CSVs too, or a later resume would import them as finished runs.
        for f in [*runs.glob("*.pkl"), *(out / n for n in ("results.csv", "trace.csv", "deltas.csv"))]:
            f.unlink(missing_ok=True)
    save_config(out, args)
    acts = lam_actions(args.n, ties=not args.no_ties)
    n_chunks = args.workers * args.chunks_per_worker
    keys = run_keys(args)
    start = time.time()

    def log(msg):
        print(f"[{time.time() - start:6.0f}s] {msg}", flush=True)

    log(f"{len(acts)} actions, ms={args.ms}, {args.workers} workers")
    if not args.fresh:
        seed_from_csv(out, runs, keys, log)

    with Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
        for key in keys:
            m, theta_noisy, which = key
            path = ckpt_path(runs, key)
            st = load_ckpt(path) if path.exists() else None
            if st and st["done"]:
                log(f"skip {which} m={m} (already done)")
                continue
            market = build_market(args, key)
            cfg = dict(m=m, k=args.k, theta_public=args.theta_public,
                       theta_base=args.theta_base, theta_noisy=theta_noisy)
            if st is None:
                st = {"done": False, "rows": [], "trace": [], "lams": [1.0] * m,
                      "round": 1, "j": 0, "moved": 0}
                for lam in args.equal_lams:
                    st["rows"].append(describe(market, [lam] * m, cfg, "equal", f"{lam:g}", which))
                save_ckpt(path, st)
            else:
                lams_txt = ";".join(f"{x:.4g}" for x in st["lams"])
                log(f"resume {which} m={m} at round {st['round']}, firm {st['j']}, lams={lams_txt}")
            t0 = time.time()
            lams, converged, rounds = dynamics(pool, market, key, acts, n_chunks, args.max_rounds,
                                               log, st, lambda: save_ckpt(path, st))
            row = describe(market, lams, cfg, "accuracy_aware", "BR", which, converged)
            row["rounds"] = rounds
            st["rows"].append(row)
            st["done"] = True
            save_ckpt(path, st)
            write_outputs(out, runs, keys)
            log(f"RUN DONE {which} m={m}: converged={converged} after {rounds} round(s), "
                f"lam_0={lams[0]:.4f}, others mean={np.mean(lams[1:]):.4f} ({time.time() - t0:.0f}s)")
            del market

    results = pd.DataFrame(write_outputs(out, runs, keys))
    # Labels read back from CSV can be numbers, labels made here are strings; unify them.
    results["lam"] = results["lam"].map(lambda v: v if v == "BR" else f"{float(v):g}")
    keys_cols = ["m", "k", "theta_public", "theta_base", "theta_noisy", "scheme", "lam"]
    wide = results.pivot_table(index=keys_cols, columns="market",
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
    log("ALL DONE")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
