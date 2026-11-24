def add_deviation_gains(grid, by):
    # gain_j = how much firm j gains from its best unilateral move to another action.
    # A profile is Nash iff neither firm can strictly gain (both gains are 0).
    grid = grid.copy()
    grid["gain1"] = grid.groupby(by + ["lam2"])["U1"].transform("max") - grid["U1"]
    grid["gain2"] = grid.groupby(by + ["lam1"])["U2"].transform("max") - grid["U2"]
    grid["is_nash"] = (grid["gain1"] <= 0) & (grid["gain2"] <= 0)
    return grid


def best_response_curves(cfg_grid):
    # Best response to each opponent action. idxmax keeps the first row, and the grid
    # is sorted by lambda, so utility ties go to the lower lambda.
    br1 = cfg_grid.loc[cfg_grid.groupby("lam2")["U1"].idxmax(), ["lam1", "lam2"]]
    br2 = cfg_grid.loc[cfg_grid.groupby("lam1")["U2"].idxmax(), ["lam1", "lam2"]]
    return br1.sort_values("lam2"), br2.sort_values("lam1")
