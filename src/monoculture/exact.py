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


def ranking_stats(values, theta):
    # top[c] = Pr[candidate c is ranked first]
    # second[e] = E[value of the best candidate other than e]
    # gets_second = E[value of the second-ranked candidate]
    values = np.asarray(values, dtype=float)
    n = len(values)
    orders = permutations(n)
    p = mallows_pmf(orders, theta)
    top = np.bincount(orders[:, 0], weights=p, minlength=n)
    best_without = np.where(orders[:, :1] == np.arange(n), values[orders[:, 1]][:, None], values[orders[:, 0]][:, None])
    second = p @ best_without
    gets_second = p @ values[orders[:, 1]]
    first = top @ values
    return first, top, second, gets_second


def pure_utilities(values, theta_a, theta_h):
    values = np.asarray(values, dtype=float)
    return utilities_from_stats(ranking_stats(values, theta_a), ranking_stats(values, theta_h))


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
