# Who gets hired depends only on rank order, so E[utility | hires] is the expected
# order statistic of each hire. Same mean as drawing values every trial, less noise.

import numpy as np

VALUE_DISTRIBUTIONS = ("uniform", "gaussian", "exponential", "pareto", "linear")


def expected_order_statistics(dist, n, n_samples=200_000, seed=0):
    # ev[r] = E[value of the (r+1)th best of n]
    r = np.arange(1, n + 1)
    if dist == "uniform":
        return (n + 1 - r) / (n + 1)
    if dist == "linear":
        return (n - r) / max(n - 1, 1)
    if dist == "exponential":
        return np.cumsum((1.0 / r)[::-1])[::-1]

    rng = np.random.default_rng(seed)
    if dist == "gaussian":
        draws = rng.standard_normal((n_samples, n))
    elif dist == "pareto":
        draws = rng.pareto(2.0, (n_samples, n)) + 1.0
    else:
        raise ValueError(f"unknown value distribution {dist!r}; choose from {VALUE_DISTRIBUTIONS}")
    return -np.sort(-draws, axis=1).mean(axis=0)
