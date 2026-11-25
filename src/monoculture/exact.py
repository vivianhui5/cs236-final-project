# Exact utilities for the K&R game: two firms, one hire each, random pick order. Exact by
# enumerating all n! rankings, so only small n is practical.
#
# Binary game: each firm plays A (the shared public ranking) or H (its own private ranking).
# Blended game: each firm plays a lambda and ranks candidates by the market score
# lam * public rank + (1 - lam) * private rank, ties broken by its own uniform random permutation.

import itertools

import numpy as np

from .mallows import dispersion_from_theta
from .market import _SCORE_SCALE


def permutations(n):
    # orders[p] lists candidates in ranked order for ranking p; orders[0] is the true order.
    return np.array(list(itertools.permutations(range(n))), dtype=np.int64)


def mallows_pmf(orders, theta):
    # Pr[ranking] ∝ dispersion ** kendall_tau, matching the sampler in mallows.py.
    pos = np.argsort(orders, axis=1)
    tau = np.triu(pos[:, :, None] > pos[:, None, :], k=1).sum(axis=(1, 2))
    weights = float(dispersion_from_theta(theta)) ** tau
    return weights / weights.sum()


def _order_values(values, orders):
    # Per ranking: its top candidate, the value of its top, and best_without[p, e], the value of
    # its best candidate other than e (what it hires picking second after the rival took e).
    first_c, second_c = orders[:, 0], orders[:, 1]
    taken_first = first_c[:, None] == np.arange(len(values))
    best_without = np.where(taken_first, values[second_c][:, None], values[first_c][:, None])
    return first_c, values[first_c], best_without


def ranking_stats(values, theta):
    # What one firm gets from a Mallows(theta) ranking, by enumeration:
    #   first        E[value of its top-ranked candidate]
    #   top[c]       Pr[candidate c is ranked first]
    #   second[e]    E[value of its best candidate other than e] (e was taken by the other firm)
    #   gets_second  E[value of its second-ranked candidate]
    values = np.asarray(values, dtype=float)
    orders = permutations(len(values))
    p = mallows_pmf(orders, theta)
    first_c, first_v, best_without = _order_values(values, orders)
    top = np.bincount(first_c, weights=p, minlength=len(values))
    return top @ values, top, p @ best_without, p @ values[orders[:, 1]]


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


def preference_orders(n, lams):
    # pref[l, a, h, t] = index (into permutations(n)) of the order in which a firm playing lams[l]
    # ranks candidates, given public ranking a, private ranking h, and tie-break permutation t.
    # Same integer key as Market: rounded score, then the tie-break value.
    orders = permutations(n)
    pos = np.argsort(orders, axis=1)  # pos[p, c] = rank of candidate c in ranking p
    code = {tuple(o): i for i, o in enumerate(orders)}
    P = len(orders)
    pref = np.empty((len(lams), P, P, P), dtype=np.int64)
    for l, lam in enumerate(lams):
        score = lam * pos[:, None, :] + (1.0 - lam) * pos[None, :, :]  # (a, h, c)
        key = np.rint(score * _SCORE_SCALE).astype(np.int64)[:, :, None, :] * n + pos[None, None]
        ranked = np.argsort(key, axis=-1).reshape(-1, n)
        pref[l] = np.array([code[tuple(r)] for r in ranked]).reshape(P, P, P)
    return pref


def blend_stats(values, theta_h, pref):
    # For each action l and public ranking a, what a firm gets when its private ranking is
    # Mallows(theta_h) and its tie-break uniform:
    #   first[l, a]      E[value of its top candidate]
    #   top[l, a, c]     Pr[candidate c is its top]
    #   second[l, a, e]  E[value of its best candidate other than e]
    values = np.asarray(values, dtype=float)
    orders = permutations(len(values))
    P = len(orders)
    w = np.broadcast_to(mallows_pmf(orders, theta_h)[:, None] / P, (P, P)).ravel()  # (h, t)
    L = pref.shape[0]
    # dist[l, a, s] = Pr[its preference order is s | public ranking a]
    dist = np.zeros((L, P, P))
    for l in range(L):
        for a in range(P):
            dist[l, a] = np.bincount(pref[l, a].ravel(), weights=w, minlength=P)
    first_c, first_v, best_without = _order_values(values, orders)
    top = dist @ np.eye(len(values))[first_c]
    return dist @ first_v, top, dist @ best_without


def blend_utilities(theta_a, stats):
    # U[l, m] = a firm's expected value playing lams[l] against a rival playing lams[m].
    # Given the public ranking a, the two firms' preference orders are independent (each depends
    # only on its own private ranking and tie-break), so the binary-game formula holds per a.
    first, top, second = stats
    p_a = mallows_pmf(permutations(top.shape[2]), theta_a)
    own_first = first @ p_a  # (l,)
    picks_second = np.einsum("a,mae,lae->lm", p_a, top, second)
    return (own_first[:, None] + picks_second) / 2
