import itertools

import numpy as np
import pytest

from monoculture.mallows import (
    dispersion_from_theta,
    expected_kendall_tau,
    kendall_tau_distance,
    sample_mallows,
)


def test_infinite_theta_is_true_ranking():
    pos = sample_mallows(np.inf, np.random.default_rng(0).random((100, 8)))
    assert (pos == np.arange(8)).all()


def test_positions_are_permutations():
    pos = sample_mallows(1 / 0.7 - 1, np.random.default_rng(1).random((500, 12)))
    assert (np.sort(pos, axis=1) == np.arange(12)).all()


@pytest.mark.parametrize("theta", [1 / 0.3 - 1, 1 / 0.7 - 1, 0.0])
def test_mean_kendall_tau_matches_closed_form(theta):
    n, trials = 10, 40_000
    pos = sample_mallows(theta, np.random.default_rng(2).random((trials, n)))
    d = kendall_tau_distance(pos)
    se = d.std() / np.sqrt(trials)
    assert abs(d.mean() - expected_kendall_tau(theta, n)) < 4 * se + 1e-9


def test_shared_uniforms_couple_monotonically():
    u = np.random.default_rng(4).random((2_000, 10))
    taus = [kendall_tau_distance(sample_mallows(t, u)) for t in (0.0, 0.25, 1.0, 4.0, np.inf)]
    for lo, hi in zip(taus, taus[1:]):
        assert (hi <= lo).all()


def test_exact_distribution_small_n():
    n, theta, trials = 4, 1.0, 200_000
    pos = sample_mallows(theta, np.random.default_rng(3).random((trials, n)))
    dispersion = float(dispersion_from_theta(theta))
    perms = list(itertools.permutations(range(n)))
    weights = np.array(
        [dispersion ** kendall_tau_distance(np.array([p]))[0] for p in perms], dtype=float
    )
    expected = weights / weights.sum()
    index = {p: i for i, p in enumerate(perms)}
    counts = np.zeros(len(perms))
    for row in map(tuple, pos):
        counts[index[row]] += 1
    assert np.abs(counts / trials - expected).max() < 0.005
