"""exp3: one noisy firm. Equal shared weights vs best-response dynamics on the exact actions.

Firm 0 has private accuracy theta_noisy; the other m-1 firms have theta_base. Every scheme
runs on two coupled markets: with_p (firm 0 noisy) and replaced (firm 0's private ranking
regenerated at theta_base from the same uniforms). The difference is the noisy firm's harm.

Best-response dynamics start from all-public and move one firm at a time to its best action.
A firm moves only when that strictly raises its utility, so a settled profile is an exact
Nash. If the dynamics are still moving after --max-rounds, they continue with epsilon moves:
a firm moves only when its gain is more than one standard error of that gain. A profile that
settles then is an epsilon-Nash. nash_kind records exact, epsilon, or none.

Writes results/exp3/{results,deltas,trace}.csv. Progress is checkpointed in runs/ after every
firm's best response, so a killed run resumes where it stopped. --fresh starts over.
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

P = 0  # the noisy firm
TIE = 1e-12  # utility differences this small are rounding, not an improvement
_ARGS = None
_MARKET = {}  # at most one market per worker, built on demand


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
    p.add_argument("--max-rounds", type=int, default=10,
                   help="rounds of exact moves, then up to as many rounds of epsilon moves")
    p.add_argument("--trials", type=int, default=5_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--chunks-per-worker", type=int, default=4)
    p.add_argument("--out", default="exp3")
    p.add_argument("--fresh", action="store_true", help="delete saved checkpoints and start over")
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def describe(market, lams, cfg, scheme, lam_label, which, kind="exact", rounds=0):
    o = market.evaluate(lams)
    others = np.arange(market.m) != P
    return {
        **cfg, "scheme": scheme, "lam": lam_label, "market": which,
        "lam_p": lams[P], "lam_others_mean": float(np.mean(np.array(lams)[others])),
        "lams": ";".join(f"{x:g}" for x in lams), "nash_kind": kind, "rounds": rounds,
        "W": o.welfare, "W_se": o.welfare_se, "efficiency": o.efficiency,
        "U_p": o.utility[P], "U_others_mean": float(o.utility[others].mean()),
        "overlap": o.overlap, "recall": o.recall, "recall_se": o.recall_se,
        "recall_public_topk": market.public_baseline()["recall"],
    }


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
    # Firm j's utility at each candidate lambda, the others fixed. Returns the means, this
    # chunk's best candidate, and the SE of that candidate's per-trial gain over lams[j].
    key, lams, j, cand = task
    if key not in _MARKET:
        _MARKET.clear()  # drop the previous run's market before building the next one
        _MARKET[key] = build_market(_ARGS, key, cache_mb=64)
    market = _MARKET[key]
    market.clear_cache()
    lams = list(lams)
    stay = market.trial_outcomes(lams)[0][:, j]
    per_trial = []
    for lam in cand:
        trial = list(lams)
        trial[j] = float(lam)
        per_trial.append(market.trial_outcomes(trial)[0][:, j])
    means = np.array([u.mean() for u in per_trial])
    b = int(np.argmax(means))
    diff = per_trial[b] - stay
    return means, b, float(diff.std(ddof=1) / np.sqrt(len(diff)))


def best_response(pool, key, lams, j, acts, n_chunks):
    # Returns (best lambda, its utility, SE of its gain over the current lambda).
    res = pool.map(_sweep, [(key, tuple(lams), j, c) for c in np.array_split(acts, n_chunks)])
    u = np.concatenate([r[0] for r in res])
    i = int(np.argmax(u))  # first maximum, so utility ties break toward the lower lambda
    starts = np.cumsum([0] + [len(r[0]) for r in res])
    c = int(np.searchsorted(starts, i, side="right") - 1)  # the chunk that holds the best
    return float(acts[i]), float(u[i]), res[c][2]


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


def should_move(lam_star, lam_now, u_star, u_now, gain_se, phase):
    # Exact phase: move on any strict improvement beyond rounding. Epsilon phase: only when
    # the gain is more than one standard error of that gain.
    margin = TIE if phase == "exact" else max(gain_se, TIE)
    return lam_star != lam_now and u_star - u_now > margin


def dynamics(pool, market, key, acts, n_chunks, max_rounds, log, st, save):
    # st holds lams, the phase (exact, then epsilon), the round, the next firm to move, and
    # the moves so far this round. It is saved after every firm, so a restart continues
    # mid-round with identical results. Returns (lams, nash_kind, total rounds).
    lams = st["lams"]
    while st["round"] <= 2 * max_rounds:
        rnd, phase = st["round"], ("exact" if st["round"] <= max_rounds else "epsilon")
        for j in range(st["j"], market.m):
            current = market.evaluate(lams).utility[j]
            lam_star, u_star, gain_se = best_response(pool, key, lams, j, acts, n_chunks)
            if should_move(lam_star, lams[j], u_star, current, gain_se, phase):
                lams[j] = lam_star
                st["moved"] += 1
            st["j"] = j + 1
            save()
        moved = st["moved"]
        st["trace"].append({"m": key[0], "theta_noisy": key[1], "market": key[2], "round": rnd,
                            "phase": phase, "moved": moved, "lams": ";".join(f"{x:.6g}" for x in lams)})
        log(f"    {key[2]} m={key[0]} round {rnd} ({phase}): {moved} firm(s) moved, lam_0={lams[0]:.4f}")
        st.update(round=rnd + 1, j=0, moved=0)
        save()
        if moved == 0:
            return lams, phase, rnd
    return lams, "none", 2 * max_rounds


def main():
    args = parse_args()
    if args.quick:
        args.trials, args.ms, args.max_rounds, args.n, args.out = 1_000, [2, 4], 4, 20, args.out + "_quick"
    out = results_dir(args.out)
    runs = out / "runs"
    runs.mkdir(exist_ok=True)
    if args.fresh:
        for f in runs.glob("*.pkl"):
            f.unlink()
    save_config(out, args)
    acts = lam_actions(args.n, ties=not args.no_ties)
    n_chunks = args.workers * args.chunks_per_worker
    keys = run_keys(args)
    start = time.time()

    def log(msg):
        print(f"[{time.time() - start:6.0f}s] {msg}", flush=True)

    log(f"{len(acts)} actions, ms={args.ms}, {args.workers} workers")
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
            lams, kind, rounds = dynamics(pool, market, key, acts, n_chunks, args.max_rounds,
                                          log, st, lambda: save_ckpt(path, st))
            st["rows"].append(describe(market, lams, cfg, "best_response", "BR", which, kind, rounds))
            st["done"] = True
            save_ckpt(path, st)
            write_outputs(out, runs, keys)
            log(f"RUN DONE {which} m={m}: {kind} Nash after {rounds} round(s), "
                f"lam_0={lams[0]:.4f}, others mean={np.mean(lams[1:]):.4f} ({time.time() - t0:.0f}s)")
            del market

    results = pd.DataFrame(write_outputs(out, runs, keys))
    # Labels read back from a checkpoint can be numbers; unify them as strings.
    results["lam"] = results["lam"].map(lambda v: v if v == "BR" else f"{float(v):g}")
    keys_cols = ["m", "k", "theta_public", "theta_base", "theta_noisy", "scheme", "lam"]
    wide = results.pivot_table(index=keys_cols, columns="market",
                               values=["recall", "W", "efficiency", "U_p", "U_others_mean", "lam_p",
                                       "lam_others_mean"],
                               aggfunc="first")
    deltas = pd.DataFrame({
        "recall_with_p": wide[("recall", "with_p")],
        "recall_replaced": wide[("recall", "replaced")],
        "delta_p": wide[("recall", "replaced")] - wide[("recall", "with_p")],
        "W_with_p": wide[("W", "with_p")],
        "W_replaced": wide[("W", "replaced")],
        "delta_W": wide[("W", "replaced")] - wide[("W", "with_p")],
        "delta_U_p": wide[("U_p", "replaced")] - wide[("U_p", "with_p")],
        "delta_U_others": wide[("U_others_mean", "replaced")] - wide[("U_others_mean", "with_p")],
        # The weights behind the best-response rows: noisy seat and the others, in both markets.
        "lam_p_with_p": wide[("lam_p", "with_p")],
        "lam_p_replaced": wide[("lam_p", "replaced")],
        "lam_others_with_p": wide[("lam_others_mean", "with_p")],
        "lam_others_replaced": wide[("lam_others_mean", "replaced")],
    }).reset_index()
    save_csv(deltas, out / "deltas.csv")
    log("ALL DONE")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
