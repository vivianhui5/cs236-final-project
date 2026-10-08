"""Post-processing of two-decision-maker (lam1, lam2) grid sweeps."""

import pandas as pd


def add_deviation_gains(grid: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Add gain1/gain2: how much each decision maker gains by its best unilateral deviation.

    `grid` has one row per (config, lam1, lam2) with columns U1, U2. A profile is a
    pure Nash equilibrium on the grid iff gain1 <= 0 and gain2 <= 0.
    """
    grid = grid.copy()
    grid["gain1"] = grid.groupby(by + ["lam2"])["U1"].transform("max") - grid["U1"]
    grid["gain2"] = grid.groupby(by + ["lam1"])["U2"].transform("max") - grid["U2"]
    grid["is_nash"] = (grid["gain1"] <= 0) & (grid["gain2"] <= 0)
    return grid


def best_response_curves(cfg_grid: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """For one config: BR of DM1 to each lam2, and BR of DM2 to each lam1."""
    br1 = cfg_grid.loc[cfg_grid.groupby("lam2")["U1"].idxmax(), ["lam1", "lam2"]]
    br2 = cfg_grid.loc[cfg_grid.groupby("lam1")["U2"].idxmax(), ["lam1", "lam2"]]
    return br1.sort_values("lam2"), br2.sort_values("lam1")
