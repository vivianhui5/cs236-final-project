import numpy as np

from monoculture import Market, lam_grid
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


def test_lam_grid():
    assert np.allclose(lam_grid(0.25), [0, 0.25, 0.5, 0.75, 1])


def test_order_statistics_sanity():
    for dist in ["uniform", "gaussian", "exponential", "pareto", "linear"]:
        ev = expected_order_statistics(dist, 8, n_samples=20_000)
        assert (np.diff(ev) < 0).all()
