# Exact utilities for the K&R binary game: two firms, one hire each, random pick order.
# Each firm plays A (the shared public ranking) or H (its own private ranking). Exact by
# enumerating all n! rankings, so only small n is practical.

import itertools

import numpy as np

from .mallows import dispersion_from_theta


def permutations(n):
    # orders[p] lists candidates in ranked order for ranking p; orders[0] is the true order.
    return np.array(list(itertools.permutations(range(n))), dtype=np.int64)


def mallows_pmf(orders, theta):
    # Pr[ranking] ∝ dispersion ** kendall_tau, matching the sampler in mallows.py.
    pos = np.argsort(orders, axis=1)
    tau = np.triu(pos[:, :, None] > pos[:, None, :], k=1).sum(axis=(1, 2))
    weights = float(dispersion_from_theta(theta)) ** tau
    return weights / weights.sum()


def ranking_stats(values, theta):
    # What one firm gets from a Mallows(theta) ranking, by enumeration:
    #   first        E[value of its top-ranked candidate]
    #   top[c]       Pr[candidate c is ranked first]
    #   second[e]    E[value of its best candidate other than e] (e was taken by the other firm)
    #   gets_second  E[value of its second-ranked candidate]
    values = np.asarray(values, dtype=float)
    orders = permutations(len(values))
    p = mallows_pmf(orders, theta)
    first_c, second_c = orders[:, 0], orders[:, 1]
    top = np.bincount(first_c, weights=p, minlength=len(values))
    taken_first = first_c[:, None] == np.arange(len(values))  # (rankings, e)
    second = p @ np.where(taken_first, values[second_c][:, None], values[first_c][:, None])
    return top @ values, top, second, p @ values[second_c]


def utilities_from_stats(stats_a, stats_h):
    # u_XY = a firm's expected value when it plays X and the other firm plays Y. Each firm picks
    # first with probability 1/2. Picking first, it gets its top candidate. Picking second, it
    # gets its best candidate other than the one the other firm took. A is one ranking both
    # firms share; each H is an independent draw, so the other firm's pick is independent of it.
    first_a, top_a, second_a, gets_second_a = stats_a
    first_h, top_h, second_h, _ = stats_h
    return dict(
        u_AA=(first_a + gets_second_a) / 2,  # same ranking: the second picker gets its #2
        u_AH=(first_a + top_h @ second_a) / 2,
        u_HA=(first_h + top_a @ second_h) / 2,
        u_HH=(first_h + top_h @ second_h) / 2,
    )


def pure_utilities(values, theta_a, theta_h):
    return utilities_from_stats(ranking_stats(values, theta_a), ranking_stats(values, theta_h))
