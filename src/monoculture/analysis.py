import numpy as np


def mean_se(x, axis=-1):
    return x.mean(axis=axis), x.std(axis=axis, ddof=1) / np.sqrt(x.shape[axis])


def best_response_curves(cfg_grid):
    # Best response to each opponent action. idxmax keeps the first row, and the grid
    # is sorted by lambda, so utility ties go to the lower lambda.
    br1 = cfg_grid.loc[cfg_grid.groupby("lam2")["U1"].idxmax(), ["lam1", "lam2"]]
    br2 = cfg_grid.loc[cfg_grid.groupby("lam1")["U2"].idxmax(), ["lam1", "lam2"]]
    return br1.sort_values("lam2"), br2.sort_values("lam1")


def nash_set(exact, eps):
    # Exact Nash when any exists. Otherwise epsilon-Nash (no deviation gains more than one SE
    # of that gain). Returns the boolean mask that counts as Nash and "exact", "epsilon", or "none".
    exact, eps = np.asarray(exact, bool), np.asarray(eps, bool)
    if exact.any():
        return exact, "exact"
    if eps.any():
        return eps, "epsilon"
    return exact, "none"
