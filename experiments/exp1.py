"""exp1: two firms, every (lam1, lam2) action pair. Sweep theta_private. Writes results/exp1/{grid,summary}.csv."""

import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from monoculture import Market, lam_actions, lam_breakpoints, lam_cell
from monoculture.analysis import nash_set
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
    p.add_argument("--out", default="exp1")
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def theta_levels(lo, hi, step):
    count = int(round((hi - lo) / step))
    return np.round(lo + step * np.arange(count + 1), 9)


def _mean_se(x, axis=-1):
    return x.mean(axis=axis), x.std(axis=axis, ddof=1) / np.sqrt(x.shape[axis])


def symmetric_game(market, acts):
    # The two firms are identical in expectation, so each profile is scored with both seat
    # assignments: u[a, b] = (U1(a, b) + U2(b, a)) / 2 per trial, the utility of playing a
    # against b. Then U1 = u[a, b] and U2 = u[b, a], and both firms' best responses mirror.
    # Gains are the best deviation's edge over the current action, with the SE of that
    # per-trial difference (same trials, so it is much smaller than U_se).
    A, T, ell = len(acts), market.trials, market.ell
    U, U_se, W, W_se, R, R_se, gain, gain_se = (np.empty((A, A)) for _ in range(8))
    for jb, b in enumerate(acts):
        col = [market.trial_outcomes([a, b]) for a in acts]  # profiles (a, b)
        row = [market.trial_outcomes([b, a]) for a in acts]  # profiles (b, a)
        u_ab = np.stack([(c[0][:, 0] + r[0][:, 1]) / 2 for c, r in zip(col, row)])  # (A, T)
        u_ba = np.stack([(r[0][:, 0] + c[0][:, 1]) / 2 for c, r in zip(col, row)])
        rec = np.stack([(c[1] + r[1]) / (2 * ell) for c, r in zip(col, row)])
        U[:, jb], U_se[:, jb] = _mean_se(u_ab)
        W[:, jb], W_se[:, jb] = _mean_se(u_ab + u_ba)
        R[:, jb], R_se[:, jb] = _mean_se(rec)
        best = int(np.argmax(U[:, jb]))
        gain[:, jb] = U[best, jb] - U[:, jb]
        gain_se[:, jb] = _mean_se(u_ab[best] - u_ab)[1]
    return dict(U=U, U_se=U_se, W=W, W_se=W_se, R=R, R_se=R_se, gain=gain, gain_se=gain_se)


def symmetric_outcomes(market, acts):
    # Per-trial (U1, U2) at every symmetric profile (a, a), shape (actions, 2, trials).
    return np.stack([market.trial_outcomes([a, a])[0].T for a in acts])


def plateau(n, acts, diag, i):
    # Lambda range of the neighbors of symmetric profile i with identical outcomes in every trial.
    lo = hi = i
    while lo > 0 and np.array_equal(diag[lo - 1], diag[i]):
        lo -= 1
    while hi < len(acts) - 1 and np.array_equal(diag[hi + 1], diag[i]):
        hi += 1
    return lam_cell(n, acts[lo])[0], lam_cell(n, acts[hi])[1]


def build(args, theta_p):
    acts = lam_actions(args.n, ties=not args.no_ties)
    market = Market(args.n, args.k, args.theta_public, [theta_p, theta_p], args.values,
                    args.trials, args.seed)
    return acts, market


def run_config(job):
    # The slow part: score every profile. The grid is saved in parts/ before any Nash labels,
    # so changing how equilibria are reported only needs finish(), not a rerun.
    args, theta_p, part = job
    if part.exists():
        return theta_p, 0.0, True
    t0 = time.time()
    acts, market = build(args, theta_p)
    s = symmetric_game(market, acts)
    a1, a2 = np.meshgrid(np.arange(len(acts)), np.arange(len(acts)), indexing="ij")
    a1, a2 = a1.ravel(), a2.ravel()
    g = pd.DataFrame({
        "lam1": acts[a1], "lam2": acts[a2],
        "U1": s["U"][a1, a2], "U2": s["U"][a2, a1],
        "U1_se": s["U_se"][a1, a2], "U2_se": s["U_se"][a2, a1],
        "W": s["W"][a1, a2], "W_se": s["W_se"][a1, a2],
        "recall": s["R"][a1, a2], "recall_se": s["R_se"][a1, a2],
        "gain1": s["gain"][a1, a2], "gain1_se": s["gain_se"][a1, a2],
        "gain2": s["gain"][a2, a1], "gain2_se": s["gain_se"][a2, a1],
    })
    g["efficiency"] = g.W / market.max_welfare
    ties = set(lam_breakpoints(args.n).tolist())
    g["lam1_tie"] = g.lam1.isin(ties)
    g["lam2_tie"] = g.lam2.isin(ties)
    g["recall_public_topk"] = market.public_baseline()["recall"]
    for c, v in reversed(list(dict(values=args.values, k=args.k, theta_public=args.theta_public,
                                   theta_private=theta_p).items())):
        g.insert(0, c, v)
    tmp = part.with_suffix(".tmp")
    pd.to_pickle(g, tmp)
    os.replace(tmp, part)
    return theta_p, time.time() - t0, False


def finish(job):
    # Nash labels and the summary for one theta_private, from its saved grid. Re-scores only
    # the symmetric profiles, which the identical-outcome bands need per trial.
    args, theta_p, part = job
    g = pd.read_pickle(part)
    g = g.drop(columns=["is_exact_nash", "is_eps_nash", "is_nash", "nash_kind"], errors="ignore")
    g["is_exact_nash"] = (g.gain1 <= 0) & (g.gain2 <= 0)
    # epsilon-Nash: no deviation gains more than one standard error of that gain.
    g["is_eps_nash"] = (g.gain1 <= g.gain1_se) & (g.gain2 <= g.gain2_se)
    # Nash means exact Nash; epsilon-Nash only stands in when this config has no exact Nash.
    mask, kind = nash_set(g.is_exact_nash, g.is_eps_nash)
    g["is_nash"], g["nash_kind"] = mask, kind
    acts, market = build(args, theta_p)
    summary = summarize(args.n, acts, g, symmetric_outcomes(market, acts))
    return g, {**{c: g[c].iloc[0] for c in CONFIG_COLS}, **summary}


def summarize(n, acts, g, diag):
    at = lambda l1, l2: g[(g.lam1 == l1) & (g.lam2 == l2)].iloc[0]
    pub, priv = at(1.0, 1.0), at(0.0, 0.0)
    opt = g.loc[g.W.idxmax()]
    cells = g[~g.lam1_tie & ~g.lam2_tie]
    sym = g[g.lam1 == g.lam2].reset_index(drop=True)  # row i is the profile (acts[i], acts[i])
    i_sym_opt = int(sym.W.idxmax())
    nash = g[g.is_nash]
    sym_mask, sym_kind = nash_set(sym.is_exact_nash, sym.is_eps_nash)
    sym_nash = sym[sym_mask]
    best_r = g.loc[g.recall.idxmax()]
    lo1, hi1, _ = lam_cell(n, opt.lam1)
    lo2, hi2, _ = lam_cell(n, opt.lam2)
    row = {
        "W_public": pub.W, "W_private": priv.W, "W_se": pub.W_se,
        "lam1_opt": opt.lam1, "lam2_opt": opt.lam2, "W_opt": opt.W,
        "lam1_opt_lo": lo1, "lam1_opt_hi": hi1, "lam2_opt_lo": lo2, "lam2_opt_hi": hi2,
        "opt_is_tie": bool(opt.lam1_tie or opt.lam2_tie),
        "W_opt_intervals": cells.W.max(),
        "opt_minus_public": opt.W - pub.W,
        "opt_beats_both": opt.W > max(pub.W, priv.W),
        "opt_is_nash": bool(opt.is_nash),
        "opt_max_deviation_gain": max(opt.gain1, opt.gain2),
        "lam_sym_opt": sym.lam1[i_sym_opt], "W_sym_opt": sym.W[i_sym_opt],
        "nash_kind": g.nash_kind.iloc[0], "n_nash": len(nash),
        "nash_profiles": ";".join(f"({r.lam1:.6g},{r.lam2:.6g})" for r in nash.itertuples()),
        "nash_lam_min": min(nash.lam1.min(), nash.lam2.min()) if len(nash) else np.nan,
        "nash_lam_max": max(nash.lam1.max(), nash.lam2.max()) if len(nash) else np.nan,
        "W_nash_mean": nash.W.mean() if len(nash) else np.nan,
        "sym_nash_kind": sym_kind, "n_sym_nash": len(sym_nash),
        "public_nash": bool(pub.is_nash),
        "recall_public_topk": g.recall_public_topk.iloc[0],
        "recall_all_public": pub.recall, "recall_all_private": priv.recall,
        "recall_at_opt": opt.recall,
        "recall_max": best_r.recall, "lam1_recall_max": best_r.lam1, "lam2_recall_max": best_r.lam2,
    }
    row["lam_sym_opt_lo"], row["lam_sym_opt_hi"] = plateau(n, acts, diag, i_sym_opt)
    if len(sym_nash):
        # Several symmetric equilibria: report the one with the highest welfare.
        i_ne = int(sym_nash.W.idxmax())
        row.update(lam_sym_nash=sym.lam1[i_ne], W_sym_nash=sym.W[i_ne],
                   sym_nash_max_gain=max(sym.gain1[i_ne], sym.gain2[i_ne]))
        row["lam_sym_nash_lo"], row["lam_sym_nash_hi"] = plateau(n, acts, diag, i_ne)
    else:
        row.update(lam_sym_nash=np.nan, W_sym_nash=np.nan, sym_nash_max_gain=np.nan,
                   lam_sym_nash_lo=np.nan, lam_sym_nash_hi=np.nan)
    return row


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

    jobs = [(args, float(t), parts / f"theta_{t:.4f}.pkl") for t in thetas]
    start = time.time()
    with Pool(args.workers) as pool:
        for i, (t, secs, cached) in enumerate(pool.imap_unordered(run_config, jobs), 1):
            note = "cached" if cached else f"{secs:.0f}s"
            print(f"[{i}/{len(jobs)}] theta_private={t:.2f} done ({note}), "
                  f"elapsed {time.time() - start:.0f}s", flush=True)

        done = pool.map(finish, jobs)
    grids, summaries = zip(*done)
    save_csv(pd.concat(grids, ignore_index=True), out / "grid.csv")
    save_csv(pd.DataFrame(summaries), out / "summary.csv")
    print(f"done in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.exit(main())
