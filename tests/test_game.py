from fractions import Fraction

import numpy as np
import pytest

from monoculture import lam_actions, lam_breakpoints, lam_cell
from monoculture.market import _SCORE_SCALE


def test_action_counts():
    assert len(lam_breakpoints(10)) == 55
    assert len(lam_breakpoints(20)) == 239
    assert len(lam_actions(10)) == 111
    assert len(lam_actions(10, ties=False)) == 56


@pytest.mark.parametrize("n", [10, 50])
def test_rounded_keys_group_scores_exactly(n):
    # The market compares rint(score * 1e6). At every action, rounded keys and exact
    # rational scores must partition the (public, private) position pairs identically.
    # n = 50 is the largest n the experiments use (exp3).
    bps = sorted({Fraction(x, x + y) for x in range(1, n) for y in range(1, n)})
    exact_acts = [Fraction(0), Fraction(1), *bps,
                  *((a + b) / 2 for a, b in zip(bps, bps[1:]))]
    a, b = (g.ravel() for g in np.meshgrid(np.arange(n), np.arange(n)))
    for lam_q in exact_acts:
        lam = float(lam_q)
        num, den = lam_q.numerator, lam_q.denominator
        exact = num * a + (den - num) * b  # score * den, an integer
        rounded = np.rint((lam * a + (1 - lam) * b) * _SCORE_SCALE).astype(np.int64)
        pairs = len(set(zip(exact.tolist(), rounded.tolist())))
        assert pairs == len(set(exact.tolist())) == len(set(rounded.tolist())), lam


def test_lam_cell():
    assert lam_cell(10, 0.0) == (0.0, 1 / 10, False)
    assert lam_cell(10, 1.0) == (9 / 10, 1.0, False)
    lo, hi, tie = lam_cell(10, 0.5)
    assert tie and lo == hi == 0.5
