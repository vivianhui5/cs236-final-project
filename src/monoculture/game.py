from fractions import Fraction

import numpy as np


def lam_breakpoints(n):
    # Every lambda in (0, 1) where two candidates can tie: x / (x + y), x and y in 1..n-1.
    fracs = sorted({Fraction(x, x + y) for x in range(1, n) for y in range(1, n)})
    return np.array([float(f) for f in fracs])


def lam_actions(n, ties=True):
    # One lambda per distinct behavior. 0 and 1 stand for the two end intervals,
    # midpoints for the inner intervals, and optionally each breakpoint (a tie point).
    bp = lam_breakpoints(n)
    acts = [0.0, 1.0, *((bp[:-1] + bp[1:]) / 2)]
    if ties:
        acts += list(bp)
    return np.sort(np.array(acts))


def lam_cell(n, lam):
    # (lo, hi, is_tie): the interval of lambdas that behave exactly like `lam`.
    bp = lam_breakpoints(n)
    hit = np.isclose(bp, lam, rtol=0, atol=1e-9)
    if hit.any():
        return float(lam), float(lam), True
    i = int(np.searchsorted(bp, lam))
    lo = 0.0 if i == 0 else float(bp[i - 1])
    hi = 1.0 if i == len(bp) else float(bp[i])
    return lo, hi, False


def lam_grid(step):
    count = int(round(1.0 / step))
    if not np.isclose(count * step, 1.0):
        raise ValueError(f"lambda step must divide 1, got {step}")
    return np.round(np.linspace(0.0, 1.0, count + 1), 9)


def best_response(market, j, lams, grid):
    lams = list(market._check_lams(lams))
    best_lam, best_u = lams[j], -np.inf
    for lam in grid:
        lams[j] = float(lam)
        u = market.evaluate(lams).utility[j]
        if u > best_u:
            best_lam, best_u = float(lam), float(u)
    return best_lam, best_u


def best_response_dynamics(market, start, grid, max_rounds=20, tol=0.0):
    lams = list(market._check_lams(start))
    for _ in range(max_rounds):
        moved = False
        for j in range(market.m):
            current = market.evaluate(lams).utility[j]
            lam_star, u_star = best_response(market, j, lams, grid)
            if u_star > current + tol and lam_star != lams[j]:
                lams[j] = lam_star
                moved = True
        if not moved:
            return lams, True
    return lams, False
