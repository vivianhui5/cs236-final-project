"""Mallows-model rankings.

Convention (matches the proposal): Pr[pi] ∝ phi ** d(pi, pi*), phi in [0, 1],
where d is the Kendall tau distance. phi = 0 returns the true ranking,
phi = 1 is uniformly random. Smaller phi = more accurate.

Candidates are indexed 0..n-1 in order of true quality (0 is best). A ranking is
stored as a position array: pos[t, i] = position of candidate i in trial t's
ranking (0 = ranked first).
"""

import numpy as np


def sample_mallows(phi: float, uniforms: np.ndarray) -> np.ndarray:
    """Sample Mallows rankings via the repeated insertion model.

    `uniforms` has shape (T, n) and supplies all randomness, so passing the same
    uniforms with different `phi` gives coupled samples (common random numbers).
    Returns positions of shape (T, n).
    """
    if not 0.0 <= phi <= 1.0:
        raise ValueError(f"phi must be in [0, 1], got {phi}")
    T, n = uniforms.shape
    pos = np.zeros((T, n), dtype=np.int64)
    for i in range(1, n):
        # Candidate i is inserted among the i better candidates at slot p in
        # {0..i}; landing at slot p creates i - p inversions.
        weights = phi ** (i - np.arange(i + 1, dtype=float))
        cdf = np.cumsum(weights)
        cdf /= cdf[-1]
        p = np.minimum(np.searchsorted(cdf, uniforms[:, i], side="right"), i)
        pos[:, :i] += pos[:, :i] >= p[:, None]
        pos[:, i] = p
    return pos


def kendall_tau_distance(pos: np.ndarray) -> np.ndarray:
    """Number of inverted pairs relative to the true order, per trial."""
    inv = pos[:, :, None] > pos[:, None, :]
    return np.triu(inv, k=1).sum(axis=(1, 2))


def expected_kendall_tau(phi: float, n: int) -> float:
    """Closed-form E[d(pi, pi*)] under Mallows(phi)."""
    if phi == 0:
        return 0.0
    if phi == 1:
        return n * (n - 1) / 4
    j = np.arange(1, n + 1)
    return n * phi / (1 - phi) - float(np.sum(j * phi**j / (1 - phi**j)))


def phi_from_kr_theta(theta):
    """Convert Kleinberg-Raghavan accuracy theta = phi_KR - 1 > 0 to our phi."""
    return 1.0 / (1.0 + np.asarray(theta, dtype=float))


def kr_theta_from_phi(phi):
    return 1.0 / np.asarray(phi, dtype=float) - 1.0
