import numpy as np

from monoculture import Market
from monoculture.exact import mallows_pmf, permutations, pure_utilities
from monoculture.values import expected_order_statistics


def test_pmf_sums_to_one_and_peaks_at_truth():
    orders = permutations(4)
    p = mallows_pmf(orders, 1.0)
    assert np.isclose(p.sum(), 1)
    assert p.argmax() == 0 and (orders[0] == np.arange(4)).all()


def test_exact_matches_monte_carlo():
    n, theta_a, theta_h = 4, 2.0, 0.8
    values = expected_order_statistics("uniform", n)
    exact = pure_utilities(values, theta_a, theta_h)
    market = Market(n, 1, theta_a, [theta_h, theta_h], "uniform", trials=200_000, seed=1)
    aa, hh, ah = market.evaluate([1, 1]), market.evaluate([0, 0]), market.evaluate([1, 0])
    mc = dict(u_AA=aa.utility, u_HH=hh.utility, u_AH=ah.utility[:1], u_HA=ah.utility[1:])
    se = dict(u_AA=aa.utility_se, u_HH=hh.utility_se, u_AH=ah.utility_se[:1], u_HA=ah.utility_se[1:])
    for key in exact:
        assert (np.abs(mc[key] - exact[key]) < 4 * se[key] + 1e-9).all(), key


def test_equal_accuracy_makes_h_indifferent():
    # against an H opponent, A and H are both independent draws at the same theta
    u = pure_utilities(expected_order_statistics("uniform", 3), 1.5, 1.5)
    assert np.isclose(u["u_HH"], u["u_AH"])
    assert u["u_HA"] > u["u_AA"]  # K&R Definition 2 under Mallows


def test_blend_corners_match_binary_game():
    from monoculture import lam_actions
    from monoculture.exact import blend_stats, blend_utilities, preference_orders

    n, theta_a, theta_h = 3, 2.0, 0.8
    values = expected_order_statistics("uniform", n)
    acts = lam_actions(n)
    U = blend_utilities(theta_a, blend_stats(values, theta_h, preference_orders(n, acts)))
    u = pure_utilities(values, theta_a, theta_h)
    corners = [U[-1, -1], U[-1, 0], U[0, -1], U[0, 0]]
    assert np.allclose(corners, [u["u_AA"], u["u_AH"], u["u_HA"], u["u_HH"]])


def test_blend_matches_monte_carlo_including_tie_actions():
    # Every action pair on n = 3, seat-averaged like exp0; tie actions use random tie-breaks.
    from monoculture import lam_actions
    from monoculture.exact import blend_stats, blend_utilities, preference_orders

    n, theta_a, theta_h = 3, 1.5, 1.0
    values = expected_order_statistics("uniform", n)
    acts = lam_actions(n)
    U = blend_utilities(theta_a, blend_stats(values, theta_h, preference_orders(n, acts)))
    market = Market(n, 1, theta_a, [theta_h, theta_h], "uniform", trials=100_000, seed=2)
    for i, a in enumerate(acts):
        for j, b in enumerate(acts):
            x, _ = market.trial_outcomes([a, b])
            y, _ = market.trial_outcomes([b, a])
            d = (x[:, 0] + y[:, 1]) / 2
            assert abs(d.mean() - U[i, j]) < 4 * d.std(ddof=1) / np.sqrt(len(d)), (a, b)
