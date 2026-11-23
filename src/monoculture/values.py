# Who gets hired depends only on rank order, so E[utility | hires] is the expected
# order statistic of each hire. Same mean as drawing values every trial, less noise.

import numpy as np

VALUE_DISTRIBUTIONS = ("uniform", "gaussian", "exponential", "pareto", "linear")

# IQR of N(0, 1). Used only to put the infinite-variance Pareto on a comparable scale.
_NORMAL_IQR = 1.3489795003921634


def distribution_scale(dist):
    # Scale of one skill draw, in skill units. Gaussian RUM noise is this wide at θ = 1.
    if dist == "gaussian" or dist == "exponential":
        return 1.0
    if dist == "uniform" or dist == "linear":
        return 1.0 / np.sqrt(12.0)
    if dist == "pareto":
        # numpy pareto(2) is Lomax(shape=2), which has no variance. Use its IQR
        # in units of a standard normal's IQR. The +1 shift in the sampler does not change it.
        quantile = lambda p: (1.0 - p) ** -0.5 - 1.0
        return (quantile(0.75) - quantile(0.25)) / _NORMAL_IQR
    raise ValueError(f"unknown value distribution {dist!r}; choose from {VALUE_DISTRIBUTIONS}")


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
