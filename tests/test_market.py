from fractions import Fraction

import numpy as np

from monoculture import Market, lam_actions
from monoculture.values import expected_order_statistics


def test_pick_order_is_balanced():
    market = Market(n=20, k=3, theta_public=1.0, theta_private=[0.25, 0.25, 0.25], trials=500)
    for j in range(3):
        assert ((market.order == j).sum(axis=1) == 3).all()


def test_perfect_rankings_hire_true_top():
    market = Market(n=10, k=2, theta_public=np.inf, theta_private=[np.inf, np.inf], trials=200)
    out = market.evaluate([0.3, 0.9])
    assert np.isclose(out.efficiency, 1.0)
    assert np.isclose(out.jaccard, 1.0)


def test_all_public_hires_public_top_set():
    market = Market(n=15, k=2, theta_public=1 / 0.6 - 1, theta_private=[1 / 0.9 - 1, 1 / 0.9 - 1], trials=2000)
    picks = market.hire([1.0, 1.0])
    expected = np.argsort(market.pos_public, axis=1)[:, :4]
    assert (np.sort(picks, axis=1) == np.sort(expected, axis=1)).all()
    assert np.isclose(market.evaluate(1.0).jaccard, market.public_baseline()["jaccard"])


def test_symmetric_utilities_when_symmetric():
    market = Market(n=12, k=1, theta_public=1.0, theta_private=[1 / 0.7 - 1, 1 / 0.7 - 1], trials=50_000)
    out = market.evaluate([0.5, 0.5])
    assert abs(out.utility[0] - out.utility[1]) < 4 * out.utility_se.max()


def test_coupled_replacement_matches_fresh_market():
    market = Market(n=10, k=1, theta_public=1.0, theta_private=[0.5, 0.1], trials=1000, seed=4)
    replaced = market.with_private_theta(1, 0.5)
    fresh = Market(n=10, k=1, theta_public=1.0, theta_private=[0.5, 0.5], trials=1000, seed=4)
    assert (replaced.pos_private == fresh.pos_private).all()
    assert (market.pos_private[1] != replaced.pos_private[1]).any()


def _reference_hire(market, lams):
    # Plain-Python spec of the hiring rule, with exact rational scores. On its turn a
    # firm takes the untaken candidate with the lowest lam * public + (1 - lam) * private,
    # ties going to the lower value in that firm's tie-break permutation.
    lams = [Fraction(lam).limit_denominator(10_000) for lam in lams]
    picks = np.empty((market.trials, market.ell), dtype=np.int64)
    for t in range(market.trials):
        taken = set()
        for turn in range(market.ell):
            j = market.order[t, turn]
            best = min(
                (c for c in range(market.n) if c not in taken),
                key=lambda c: (lams[j] * market.pos_public[t, c]
                               + (1 - lams[j]) * market.pos_private[j, t, c],
                               market._tiebreak[j, t, c]),
            )
            taken.add(best)
            picks[t, turn] = best
    return picks


def test_hiring_matches_reference_implementation():
    n = 8
    market = Market(n=n, k=2, theta_public=1.0, theta_private=[0.3, 0.6, 0.1], trials=300, seed=7)
    rng = np.random.default_rng(0)
    acts = lam_actions(n)
    profiles = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5]]  # 0.5 is a tie point
    profiles += [list(rng.choice(acts, size=3)) for _ in range(5)]
    for lams in profiles:
        picks = market.hire(lams)
        assert (picks == _reference_hire(market, lams)).all(), lams
        out = market.evaluate(lams)
        vals = market.ev[picks]
        for j in range(3):
            assert np.isclose(out.utility[j], (vals * (market.order == j)).sum(axis=1).mean())
        assert np.isclose(out.welfare, out.utility.sum())


def test_order_statistics_sanity():
    for dist in ["uniform", "gaussian", "exponential", "pareto", "linear"]:
        ev = expected_order_statistics(dist, 8, n_samples=20_000)
        assert (np.diff(ev) < 0).all()
