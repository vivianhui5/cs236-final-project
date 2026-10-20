# Pr[pi] ∝ phi ** kendall_tau(pi, pi*), phi in [0, 1]. Smaller phi = more accurate.
# Candidates 0..n-1 in true order (0 is best).
# pos[t, i] = rank of candidate i in trial t (0 = first).

import numpy as np


def sample_mallows(phi, uniforms):
    # Repeated insertion. Same `uniforms` (T, n) with a different phi stays coupled.
    if not 0.0 <= phi <= 1.0:
        raise ValueError(f"phi must be in [0, 1], got {phi}")
    T, n = uniforms.shape
    pos = np.zeros((T, n), dtype=np.int64)
    for i in range(1, n):
        # slot p in 0..i; inversions = i - p
        weights = phi ** (i - np.arange(i + 1, dtype=float))
        cdf = np.cumsum(weights)
        cdf /= cdf[-1]
        p = np.minimum(np.searchsorted(cdf, uniforms[:, i], side="right"), i)
        pos[:, :i] += pos[:, :i] >= p[:, None]
        pos[:, i] = p
    return pos


def kendall_tau_distance(pos):
    inv = pos[:, :, None] > pos[:, None, :]
    return np.triu(inv, k=1).sum(axis=(1, 2))


def expected_kendall_tau(phi, n):
    if phi == 0:
        return 0.0
    if phi == 1:
        return n * (n - 1) / 4
    j = np.arange(1, n + 1)
    return n * phi / (1 - phi) - float(np.sum(j * phi**j / (1 - phi**j)))


def phi_from_kr_theta(theta):
    # K&R: theta = phi_KR - 1, larger = more accurate. Ours is 1 / (1 + theta).
    return 1.0 / (1.0 + np.asarray(theta, dtype=float))
