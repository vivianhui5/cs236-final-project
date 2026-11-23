# Exact two-firm, one-hire utilities under Mallows, by enumerating all n! rankings.
# Only practical for small n (n! rankings per theta).

import itertools

import numpy as np

from .mallows import dispersion_from_theta


def permutations(n):
    # orders[p] lists candidates in ranked order for ranking p
    return np.array(list(itertools.permutations(range(n))), dtype=np.int64)


def mallows_pmf(orders, theta):
    n = orders.shape[1]
    pos = np.argsort(orders, axis=1)
    inv = pos[:, :, None] > pos[:, None, :]
    tau = np.triu(inv, k=1).sum(axis=(1, 2))
    weights = float(dispersion_from_theta(theta)) ** tau
    return weights / weights.sum()


def _std_norm_cdf(x):
    # Abramowitz and Stegun 7.1.26. Absolute error under 1.5e-7.
    x = np.asarray(x, dtype=float)
    t = 1.0 / (1.0 + 0.3275911 * np.abs(x) / np.sqrt(2.0))
    poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    erf = 1.0 - poly * np.exp(-0.5 * x * x)
    return 0.5 * (1.0 + np.sign(x) * erf)


def _order_prob(mu, first, middle, last):
    # P(Y_first > Y_middle > Y_last) for independent N(mu_i, 1), by integrating out the middle.
    center = mu[middle]
    grid = np.linspace(center - 15.0, center + 15.0, 6001)
    step = grid[1] - grid[0]
    dens = np.exp(-0.5 * (grid - center) ** 2) * 0.3989422804014327
    integrand = dens * (1.0 - _std_norm_cdf(grid - mu[first])) * _std_norm_cdf(grid - mu[last])
    return float(((integrand[0] + integrand[-1]) * 0.5 + integrand[1:-1].sum()) * step)


def rum_pmf(orders, theta, values, scale):
    # Exact ranking probabilities under the Gaussian RUM. n = 3 only: exp0's grid.
    values = np.asarray(values, dtype=float)
    theta = float(theta)
    if theta < 0:
        raise ValueError(f"theta must be nonnegative, got {theta}")
    if values.shape[0] != 3:
        raise ValueError(
            f"exact Gaussian RUM probabilities are implemented for n=3, got n={values.shape[0]}; use --method mc"
        )
    if np.isinf(theta):
        true = tuple(int(i) for i in np.argsort(-values, kind="mergesort"))
        p = np.zeros(len(orders))
        for i, order in enumerate(orders):
            if tuple(int(c) for c in order) == true:
                p[i] = 1.0
                return p
        raise RuntimeError("true order missing from the permutation list")
    scale = float(scale)
    if not scale > 0:
        raise ValueError(f"skill scale must be positive, got {scale}")
    mu = theta * values / scale
    p = np.array([_order_prob(mu, int(order[0]), int(order[1]), int(order[2])) for order in orders])
    total = float(p.sum())
    if abs(total - 1.0) > 1e-6:
        raise RuntimeError(f"RUM ranking probabilities sum to {total}, not 1")
    return p / total


def ranking_stats(values, theta, ranking="mallows", scale=None):
    # top[c] = Pr[candidate c is ranked first]
    # second[e] = E[value of the best candidate other than e]
    # gets_second = E[value of the second-ranked candidate]
    values = np.asarray(values, dtype=float)
    n = len(values)
    orders = permutations(n)
    if ranking == "mallows":
        p = mallows_pmf(orders, theta)
    elif ranking == "rum":
        p = rum_pmf(orders, theta, values, scale)
    else:
        raise ValueError(f"ranking must be mallows or rum, got {ranking!r}")
    top = np.bincount(orders[:, 0], weights=p, minlength=n)
    best_without = np.where(orders[:, :1] == np.arange(n), values[orders[:, 1]][:, None], values[orders[:, 0]][:, None])
    second = p @ best_without
    gets_second = p @ values[orders[:, 1]]
    first = top @ values
    return first, top, second, gets_second


def pure_utilities(values, theta_a, theta_h, ranking="mallows", scale=None):
    values = np.asarray(values, dtype=float)
    return utilities_from_stats(
        ranking_stats(values, theta_a, ranking, scale),
        ranking_stats(values, theta_h, ranking, scale),
    )


def utilities_from_stats(stats_a, stats_h):
    # Utilities of one firm in the K&R game (two firms, one hire each, random order).
    # u_XY = my utility when I play X and the other firm plays Y.
    # A is one shared draw; each H is an independent draw.
    fa, ta, sa, ga = stats_a
    fh, th, sh, _ = stats_h
    return dict(
        u_AA=(fa + ga) / 2,
        u_AH=(fa + th @ sa) / 2,
        u_HA=(fh + ta @ sh) / 2,
        u_HH=(fh + th @ sh) / 2,
    )
