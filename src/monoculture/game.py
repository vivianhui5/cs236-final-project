import numpy as np


def lam_grid(step):
    count = int(round(1.0 / step))
    if not np.isclose(count * step, 1.0):
        raise ValueError(f"lambda step must divide 1, got {step}")
    return np.round(np.linspace(0.0, 1.0, count + 1), 9)


def best_response(market, j, lams, grid):
    lams = list(market._check_lams(lams))
    best_lam, best_u = lams[j], -np.inf
    for lam in grid:
        lams[j] = float(lam)
        u = market.evaluate(lams).utility[j]
        if u > best_u:
            best_lam, best_u = float(lam), float(u)
    return best_lam, best_u


def best_response_dynamics(market, start, grid, max_rounds=20, tol=0.0):
    lams = list(market._check_lams(start))
    for _ in range(max_rounds):
        moved = False
        for j in range(market.m):
            current = market.evaluate(lams).utility[j]
            lam_star, u_star = best_response(market, j, lams, grid)
            if u_star > current + tol and lam_star != lams[j]:
                lams[j] = lam_star
                moved = True
        if not moved:
            return lams, True
    return lams, False
