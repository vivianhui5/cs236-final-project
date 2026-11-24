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
