import math

import numpy as np

from monoculture import Market
from monoculture.exact import permutations, pure_utilities, rum_pmf
from monoculture.mallows import kendall_tau_distance
from monoculture.rum import sample_rum
from monoculture.values import distribution_scale, expected_order_statistics


def test_infinite_theta_is_true_ranking():
    latent = expected_order_statistics("gaussian", 8)
    noise = np.random.default_rng(0).standard_normal((100, 8))
    pos = sample_rum(np.inf, noise, latent, distribution_scale("gaussian"))
    assert (pos == np.arange(8)).all()


def test_positions_are_permutations_and_accuracy_lowers_tau():
    n, trials = 12, 8_000
    latent = expected_order_statistics("gaussian", n)
    scale = distribution_scale("gaussian")
    noise = np.random.default_rng(1).standard_normal((trials, n))
    taus = []
    for theta in (0.0, 0.25, 1.0, 4.0):
        pos = sample_rum(theta, noise, latent, scale)
        assert (np.sort(pos, axis=1) == np.arange(n)).all()
        taus.append(kendall_tau_distance(pos).mean())
    assert taus[0] > taus[1] > taus[2] > taus[3]
    # θ = 0 is pure noise, so the ranking is uniform.
    se = kendall_tau_distance(sample_rum(0.0, noise, latent, scale)).std() / np.sqrt(trials)
    assert abs(taus[0] - n * (n - 1) / 4) < 4 * se + 1e-9


def test_zero_theta_pmf_is_uniform_and_sums_to_one():
    values = expected_order_statistics("uniform", 3)
    orders = permutations(3)
    p0 = rum_pmf(orders, 0.0, values, distribution_scale("uniform"))
    assert np.allclose(p0, 1 / 6, atol=1e-6)
    p = rum_pmf(orders, 1.5, values, distribution_scale("uniform"))
    assert np.isclose(p.sum(), 1)
    assert p.argmax() == 0


def test_exact_matches_monte_carlo():
    n, theta_a, theta_h = 3, 1.5, 0.4
    values = expected_order_statistics("uniform", n)
    scale = distribution_scale("uniform")
    exact = pure_utilities(values, theta_a, theta_h, "rum", scale)
    market = Market(n, 1, theta_a, [theta_h, theta_h], "uniform", trials=80_000, seed=1, ranking="rum")
    aa, hh, ah = market.evaluate([1, 1]), market.evaluate([0, 0]), market.evaluate([1, 0])
    mc = dict(u_AA=aa.utility, u_HH=hh.utility, u_AH=ah.utility[:1], u_HA=ah.utility[1:])
    se = dict(u_AA=aa.utility_se, u_HH=hh.utility_se, u_AH=ah.utility_se[:1], u_HA=ah.utility_se[1:])
    for key in exact:
        assert (np.abs(mc[key] - exact[key]) < 4 * se[key] + 1e-9).all(), key


def test_equal_accuracy_makes_h_indifferent():
    values = expected_order_statistics("uniform", 3)
    u = pure_utilities(values, 1.5, 1.5, "rum", distribution_scale("uniform"))
    assert np.isclose(u["u_HH"], u["u_AH"])


def test_coupled_replacement_matches_fresh_market():
    market = Market(n=10, k=1, theta_public=1.0, theta_private=[0.5, 0.1], trials=1000, seed=4, ranking="rum")
    replaced = market.with_private_theta(1, 0.5)
    fresh = Market(n=10, k=1, theta_public=1.0, theta_private=[0.5, 0.5], trials=1000, seed=4, ranking="rum")
    assert (replaced.pos_private == fresh.pos_private).all()
    assert (market.pos_private[1] != replaced.pos_private[1]).any()


def test_perfect_rankings_hire_true_top():
    market = Market(
        n=10, k=2, theta_public=np.inf, theta_private=[np.inf, np.inf], trials=30, seed=2,
        ranking="rum", resample_values=True,
    )
    out = market.evaluate([0.3, 0.9])
    assert np.isclose(out.efficiency, 1.0)
    assert np.isclose(out.jaccard, 1.0)


def test_cdf_approximation():
    xs = np.linspace(-4, 4, 17)
    approx = [0.5 * (1 + math.erf(x / math.sqrt(2))) for x in xs]
    from monoculture.exact import _std_norm_cdf
    assert np.max(np.abs(_std_norm_cdf(xs) - approx)) < 2e-7
