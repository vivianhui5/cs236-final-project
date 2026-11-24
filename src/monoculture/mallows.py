# Accuracy θ >= 0, as in Kleinberg and Raghavan. Larger θ is closer to the true ranking.
# Their Mallows model is Pr[pi] ∝ φ ** (-kendall_tau) with φ = 1 + θ > 1.
# The insertion sampler uses the dispersion 1/φ = 1/(1+θ). θ = 0 is a uniform
# permutation. θ = inf is the true ranking.
# Candidates 0..n-1 in true order (0 is best).
# pos[t, i] = rank of candidate i in trial t (0 = first).

import numpy as np


def dispersion_from_theta(theta):
    theta = np.asarray(theta, dtype=float)
    if np.any(theta < 0):
        raise ValueError(f"theta must be nonnegative, got {theta}")
    return 1.0 / (1.0 + theta)


def sample_mallows(theta, uniforms):
    # Repeated insertion. Candidate i goes into slot p in 0..i among candidates 0..i-1,
    # creating i - p inversions, with probability ∝ dispersion ** (i - p).
    # Column 0 of `uniforms` (T, n) is unused: candidate 0 has only one slot.
    # Same `uniforms` with a larger theta puts every candidate in the same or a later
    # slot, so the Kendall tau (count) of each trial can only fall (tested). The set of
    # inverted pairs can still change: a pair can be inverted at the larger theta only.
    dispersion = float(dispersion_from_theta(theta))
    T, n = uniforms.shape
    pos = np.zeros((T, n), dtype=np.int64)
    for i in range(1, n):
        # slot p in 0..i; inversions = i - p
        weights = dispersion ** (i - np.arange(i + 1, dtype=float))
        cdf = np.cumsum(weights)
        cdf /= cdf[-1]
        p = np.minimum(np.searchsorted(cdf, uniforms[:, i], side="right"), i)
        pos[:, :i] += pos[:, :i] >= p[:, None]
        pos[:, i] = p
    return pos


def kendall_tau_distance(pos):
    inv = pos[:, :, None] > pos[:, None, :]
    return np.triu(inv, k=1).sum(axis=(1, 2))


def expected_kendall_tau(theta, n):
    dispersion = float(dispersion_from_theta(theta))
    if dispersion == 0:
        return 0.0
    if dispersion == 1:
        return n * (n - 1) / 4
    j = np.arange(1, n + 1)
    return n * dispersion / (1 - dispersion) - float(np.sum(j * dispersion**j / (1 - dispersion**j)))
