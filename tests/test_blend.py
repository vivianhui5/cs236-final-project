import numpy as np

from experiments.exp4_blend_kendall import blend_taus, reference_tau
from monoculture.mallows import kendall_tau_distance, sample_mallows


def test_endpoints_recover_each_ranking():
    rng = np.random.default_rng(0)
    n, trials = 6, 30
    pos_a = sample_mallows(1.0, rng.random((trials, n)))
    pos_b = sample_mallows(0.4, rng.random((trials, n)))
    tie = rng.permuted(np.tile(np.arange(n), (trials, 1)), axis=1)
    taus = blend_taus(pos_a, pos_b, np.array([0.0, 1.0]), tie)
    assert np.array_equal(taus[0], kendall_tau_distance(pos_b))
    assert np.array_equal(taus[1], kendall_tau_distance(pos_a))


def test_perfect_ranking_stays_perfect_at_full_weight():
    rng = np.random.default_rng(1)
    n, trials = 5, 10
    pos_a = sample_mallows(np.inf, rng.random((trials, n)))
    pos_b = sample_mallows(0.2, rng.random((trials, n)))
    tie = rng.permuted(np.tile(np.arange(n), (trials, 1)), axis=1)
    taus = blend_taus(pos_a, pos_b, np.array([1.0]), tie)
    assert np.all(taus == 0)


def test_reference_uses_the_more_accurate_ranking():
    tau1 = np.array([3.0, 5.0])
    tau2 = np.array([10.0, 12.0])
    assert np.array_equal(reference_tau(1.0, 0.2, tau1, tau2), tau1)
    assert np.array_equal(reference_tau(0.2, 1.0, tau1, tau2), tau2)
    assert np.allclose(reference_tau(0.5, 0.5, tau1, tau2), 0.5 * (tau1 + tau2))
