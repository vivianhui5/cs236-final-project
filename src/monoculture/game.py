"""Game-theoretic analysis on a grid of blending weights."""

import numpy as np

from .market import Market


def lam_grid(step: float) -> np.ndarray:
    count = int(round(1.0 / step))
    if not np.isclose(count * step, 1.0):
        raise ValueError(f"lambda step must divide 1, got {step}")
    return np.round(np.linspace(0.0, 1.0, count + 1), 9)


def best_response(market: Market, j: int, lams, grid) -> tuple[float, float, np.ndarray]:
    """Best weight for decision maker j holding the others fixed.

    Returns (best lam, best utility, utility of j at every grid point).
    """
    lams = list(market._check_lams(lams))
    utils = np.empty(len(grid))
    for g, lam in enumerate(grid):
        lams[j] = lam
        utils[g] = market.evaluate(lams).utility[j]
    best = int(np.argmax(utils))
    return float(grid[best]), float(utils[best]), utils


def deviation_gains(market: Market, lams, grid) -> np.ndarray:
    """For each j: max over grid of U_j(lam', lam_-j) - U_j(lam). <= 0 means no profitable deviation."""
    base = market.evaluate(lams).utility
    return np.array(
        [best_response(market, j, lams, grid)[1] - base[j] for j in range(market.m)]
    )


def best_response_dynamics(market: Market, start, grid, max_rounds: int = 20, tol: float = 0.0):
    """Sequential (round-robin) best-response dynamics on the grid.

    A decision maker only moves if it gains more than `tol`. Returns
    (final lams, converged, history list of lam tuples).
    """
    lams = list(market._check_lams(start))
    history = [tuple(lams)]
    for _ in range(max_rounds):
        moved = False
        for j in range(market.m):
            current = market.evaluate(lams).utility[j]
            lam_star, u_star, _ = best_response(market, j, lams, grid)
            if u_star > current + tol and lam_star != lams[j]:
                lams[j] = lam_star
                moved = True
                history.append(tuple(lams))
        if not moved:
            return lams, True, history
    return lams, False, history
