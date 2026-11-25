"""exp0: K&R Figure 3, and the same game with blending. Two firms, one hire each.

--game binary: each firm plays A (all public, lam = 1) or H (all private, lam = 0).
--game blend: each firm plays any exact lambda action (lam_actions(n)).
Writes results/exp0/equilibria{_blend}{_mc}.csv: _blend for the blended game, _mc for Monte Carlo.
"""

import argparse
import time

import numpy as np
import pandas as pd

from monoculture import Market, lam_actions
from monoculture.exact import (blend_stats, blend_utilities, preference_orders, ranking_stats,
                               utilities_from_stats)
from monoculture.io import results_dir, save_config, save_csv
from monoculture.values import expected_order_statistics

TOL = 1e-12  # utilities summed in different orders differ by ~1e-17; that is a tie


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--game", choices=["binary", "blend"], default="binary")
    p.add_argument("--method", choices=["exact", "mc"], default="exact")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--values", default="uniform")
    p.add_argument("--theta-max", type=float, default=4.0)
    p.add_argument("--grid", type=int, default=None,
                   help="steps from 0 to theta-max (default 100 exact, 40 mc)")
    p.add_argument("--trials", type=int, default=20_000, help="mc only")
    p.add_argument("--seed", type=int, default=0, help="mc only")
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def cells(thetas):
    for i, theta_h in enumerate(thetas):
        for j, theta_a in enumerate(thetas):
            yield i, j, theta_h, theta_a


def market(args, theta_h, theta_a):
    # Every cell uses the same seed, so all cells share draws and their errors are correlated.
    return Market(args.n, 1, theta_a, [theta_h, theta_h], args.values, args.trials, args.seed)


def seat_averaged(m, lams):
    # u[a, b, t] = trial-t value of playing lams[a] against lams[b], averaged over the two seats.
    L = len(lams)
    u = np.zeros((L, L, m.trials))
    for a in range(L):
        for b in range(L):
            x, _ = m.trial_outcomes([lams[a], lams[b]])
            u[a, b] += x[:, 0] / 2
            u[b, a] += x[:, 1] / 2
    return u


# ---- binary game -------------------------------------------------------------------------------

def binary_utilities(args, thetas):
    if args.method == "exact":
        values = expected_order_statistics(args.values, args.n)
        stats = [ranking_stats(values, t) for t in thetas]
        for i, j, theta_h, theta_a in cells(thetas):
            yield theta_h, theta_a, utilities_from_stats(stats[j], stats[i])
        return
    for i, j, theta_h, theta_a in cells(thetas):
        u = seat_averaged(market(args, theta_h, theta_a), [0.0, 1.0]).mean(axis=2)
        yield theta_h, theta_a, dict(u_AA=u[1, 1], u_AH=u[1, 0], u_HA=u[0, 1], u_HH=u[0, 0])


def binary_row(theta_h, theta_a, u):
    # A corner is an equilibrium when switching does not strictly gain.
    aa_eq, hh_eq = u["u_AA"] >= u["u_HA"], u["u_HH"] >= u["u_AH"]
    region = {(True, False): "AA", (False, True): "HH", (True, True): "AA+HH"}.get(
        (aa_eq, hh_eq), "AH")
    w_aa, w_hh = 2 * u["u_AA"], 2 * u["u_HH"]
    return dict(theta_h=theta_h, theta_a=theta_a, **u,
                W_AA=w_aa, W_HH=w_hh, W_AH=u["u_AH"] + u["u_HA"],
                AA_is_eq=aa_eq, HH_is_eq=hh_eq, region=region,
                monoculture_harm=bool(aa_eq and w_aa < w_hh))


# ---- blended game ------------------------------------------------------------------------------

def blend_utilities_grid(args, thetas, acts):
    # Yields U[a, b] (mean value of playing acts[a] against acts[b]) and, for mc, per-trial values.
    if args.method == "exact":
        values = expected_order_statistics(args.values, args.n)
        pref = preference_orders(args.n, acts)
        stats = [blend_stats(values, t, pref) for t in thetas]
        for i, j, theta_h, theta_a in cells(thetas):
            yield theta_h, theta_a, blend_utilities(theta_a, stats[i]), None
        return
    start = time.time()
    for i, j, theta_h, theta_a in cells(thetas):
        u = seat_averaged(market(args, theta_h, theta_a), acts)
        yield theta_h, theta_a, u.mean(axis=2), u
        if j == len(thetas) - 1:
            print(f"  theta_H={theta_h:.2f} done ({time.time() - start:.0f}s)")


def blend_row(theta_h, theta_a, U, u, acts):
    # Nash means no strict gain (within TOL). Seats are identical: firm 1 gets U[a, b], firm 2
    # U[b, a]. The symmetric Nash reported is the highest-welfare one. In mc, only where no exact
    # symmetric Nash exists does an epsilon-Nash stand in (gain within one paired SE).
    pub = len(acts) - 1  # acts is sorted, so lam = 1 is last
    W = U + U.T
    best = U.max(axis=0)  # best[b] = best value against b
    aa_dev = int(np.argmax(U[:, pub]))
    aa_gain = best[pub] - U[pub, pub]
    aa_nash = bool(aa_gain <= TOL)
    a1, a2 = np.unravel_index(np.argmax(W), W.shape)
    diag = np.diag(W)
    sym_gain = best - np.diag(U)
    sym_exact = np.flatnonzero(sym_gain <= TOL)
    kind, sym = "exact", sym_exact
    if not len(sym) and u is not None:
        dev = U.argmax(axis=0)
        se = np.array([(u[dev[b], b] - u[b, b]).std(ddof=1) for b in range(len(acts))])
        sym = np.flatnonzero(sym_gain <= se / np.sqrt(u.shape[2]))
        kind = "epsilon"
    s = sym[np.argmax(diag[sym])] if len(sym) else None
    row = dict(
        theta_h=theta_h, theta_a=theta_a,
        W_AA=W[pub, pub], W_HH=W[0, 0],
        AA_is_nash=aa_nash, AA_dev_lam=acts[aa_dev], AA_gain=aa_gain,
        lam1_opt=acts[a1], lam2_opt=acts[a2], W_opt=W[a1, a2],
        lam_sym_opt=acts[np.argmax(diag)], W_sym_opt=diag.max(),
        sym_nash_kind=kind if len(sym) else "none", n_sym_nash=len(sym),
        lam_sym_nash=acts[s] if s is not None else np.nan,
        W_sym_nash=diag[s] if s is not None else np.nan,
        # K&R's harm, now with every action available: all-public is Nash but some profile is better.
        monoculture_harm=bool(aa_nash and W[a1, a2] > W[pub, pub] + TOL),
    )
    if u is not None:
        row["AA_gain_se"] = (u[aa_dev, pub] - u[pub, pub]).std(ddof=1) / np.sqrt(u.shape[2])
    return row


def main():
    args = parse_args()
    if args.grid is None:
        args.grid = 100 if args.method == "exact" else 40
    if args.quick:
        args.grid, args.trials = 10, 2_000
    out = results_dir("exp0_quick" if args.quick else "exp0")
    suffix = ("_blend" if args.game == "blend" else "") + ("_mc" if args.method == "mc" else "")
    save_config(out, args, f"config{suffix}.json")

    thetas = np.linspace(0, args.theta_max, args.grid + 1)
    if args.game == "binary":
        rows = [binary_row(*cell) for cell in binary_utilities(args, thetas)]
    else:
        acts = lam_actions(args.n)
        rows = [blend_row(th, ta, U, u, acts) for th, ta, U, u in blend_utilities_grid(args, thetas, acts)]
    save_csv(pd.DataFrame(rows), out / f"equilibria{suffix}.csv")


if __name__ == "__main__":
    main()
