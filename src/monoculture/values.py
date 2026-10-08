"""Candidate values.

Mallows rankings depend only on the true order of candidates, not on their
values, so who gets hired is independent of the values given the order. Hence
E[utility] = sum over hires of E[value of the r-th best candidate]. We use the
expected order statistics directly (a Rao-Blackwellized estimator), which gives
the same expectation as drawing fresh values per trial but with less noise.
"""

import numpy as np

VALUE_DISTRIBUTIONS = ("uniform", "gaussian", "exponential", "pareto", "linear")


def expected_order_statistics(
    dist: str, n: int, n_samples: int = 200_000, seed: int = 0
) -> np.ndarray:
    """Return ev with ev[r] = E[value of the (r+1)-th best of n candidates]."""
    r = np.arange(1, n + 1)
    if dist == "uniform":  # Uniform[0, 1]
        return (n + 1 - r) / (n + 1)
    if dist == "linear":  # deterministic x_r = (n - r) / (n - 1), from 1 down to 0
        return (n - r) / max(n - 1, 1)
    if dist == "exponential":  # Exp(1): E[X_(r)] = sum_{j=r}^{n} 1/j
        return np.cumsum((1.0 / r)[::-1])[::-1]

    rng = np.random.default_rng(seed)
    if dist == "gaussian":
        draws = rng.standard_normal((n_samples, n))
    elif dist == "pareto":  # Pareto with shape 2 (heavy tail), min value 1
        draws = rng.pareto(2.0, (n_samples, n)) + 1.0
    else:
        raise ValueError(f"unknown value distribution {dist!r}; choose from {VALUE_DISTRIBUTIONS}")
    return -np.sort(-draws, axis=1).mean(axis=0)
