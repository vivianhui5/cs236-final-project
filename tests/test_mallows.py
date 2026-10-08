import itertools

import numpy as np
import pytest

from monoculture.mallows import expected_kendall_tau, kendall_tau_distance, sample_mallows


def test_phi_zero_is_true_ranking():
    pos = sample_mallows(0.0, np.random.default_rng(0).random((100, 8)))
    assert (pos == np.arange(8)).all()


def test_positions_are_permutations():
    pos = sample_mallows(0.7, np.random.default_rng(1).random((500, 12)))
    assert (np.sort(pos, axis=1) == np.arange(12)).all()


@pytest.mark.parametrize("phi", [0.3, 0.7, 1.0])
def test_mean_kendall_tau_matches_closed_form(phi):
    n, trials = 10, 40_000
    pos = sample_mallows(phi, np.random.default_rng(2).random((trials, n)))
    d = kendall_tau_distance(pos)
    se = d.std() / np.sqrt(trials)
    assert abs(d.mean() - expected_kendall_tau(phi, n)) < 4 * se + 1e-9


def test_exact_distribution_small_n():
    n, phi, trials = 4, 0.5, 200_000
    pos = sample_mallows(phi, np.random.default_rng(3).random((trials, n)))
    perms = list(itertools.permutations(range(n)))
    weights = np.array(
        [phi ** kendall_tau_distance(np.array([p]))[0] for p in perms], dtype=float
    )
    expected = weights / weights.sum()
    index = {p: i for i, p in enumerate(perms)}
    counts = np.zeros(len(perms))
    for row in map(tuple, pos):
        counts[index[row]] += 1
    assert np.abs(counts / trials - expected).max() < 0.005
