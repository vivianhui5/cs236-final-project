import itertools
from fractions import Fraction

import numpy as np

from monoculture import lam_actions, lam_breakpoints, lam_cell
from monoculture.market import _SCORE_SCALE


def test_action_counts():
    assert len(lam_breakpoints(10)) == 55
    assert len(lam_breakpoints(20)) == 239
    assert len(lam_actions(10)) == 111
    assert len(lam_actions(10, ties=False)) == 56


def test_rounded_ties_match_exact_ties():
    # The market compares rint(score * 1e6). At every action, two (public, private)
    # position pairs must round to the same key exactly when their rational scores are equal.
    n = 10
    exact = {float(f): f for f in {Fraction(x, x + y) for x in range(1, n) for y in range(1, n)}}
    points = list(itertools.product(range(n), range(n)))
    for lam in lam_actions(n):
        lam_q = exact.get(lam, Fraction(lam))
        for (a1, b1), (a2, b2) in itertools.combinations(points, 2):
            rounded = (np.rint((lam * a1 + (1 - lam) * b1) * _SCORE_SCALE)
                       == np.rint((lam * a2 + (1 - lam) * b2) * _SCORE_SCALE))
            true = lam_q * a1 + (1 - lam_q) * b1 == lam_q * a2 + (1 - lam_q) * b2
            assert rounded == true, (lam, a1, b1, a2, b2)


def test_lam_cell():
    assert lam_cell(10, 0.0) == (0.0, 1 / 10, False)
    assert lam_cell(10, 1.0) == (9 / 10, 1.0, False)
    lo, hi, tie = lam_cell(10, 0.5)
    assert tie and lo == hi == 0.5
