# CS236 final project

Aarna Pal-Yadav and Vivian Hui. Simulations for blending a public ranking with each firm's private ranking. The precedent is Kleinberg and Raghavan, "Algorithmic Monoculture and Social Welfare" (PNAS 2021). K&R give each firm a binary choice. This code lets each firm choose a weight, and the weight is an exact lambda action.

The repo is a simulation library plus one script per experiment. Experiments write CSVs. Plot scripts only read those CSVs. There are no notebooks. There is no uniform lambda grid and no random-utility ranking on this branch. The Gaussian random-utility variant lives on the `rum` branch.

## Model

- `n` candidates, indexed `0 .. n-1` in true order. Index 0 is the best. `m` firms each hire `k` candidates. Require `n >= m*k`. `ell = m*k` is the number of hires and the size of the true top set.
- Candidate values are i.i.d. from `--values`. Scripts default to standard `gaussian`. Other options: `uniform` on [0, 1], `exponential` rate 1, `pareto` shape 2 (shifted to min 1), or deterministic `linear` from 1 down to 0. Utilities use the expected order statistics of that distribution (`src/monoculture/values.py`). Same expectation as redrawing values every trial, lower variance. Do not sample values inside the loop.
- A ranking is a Mallows draw centered on the true order, parameterized by accuracy `theta >= 0`. Larger theta is closer to the true ranking. `theta = 0` is uniform over permutations. `theta = inf` is the true ranking. K&R write `Pr[pi] ∝ phi ** (-kendall_tau)` with `phi = 1 + theta > 1`. The sampler inserts with dispersion `1 / (1 + theta)`. The public ranking has `theta_public`. Firm `j` has `theta_private[j]`.
- Stored rankings are position arrays. `pos[t, i]` is the rank of candidate `i` in trial `t`, and 0 means ranked first. `np.argsort(pos, axis=1)` turns it into a list of candidates in ranked order.
- Firm `j` scores candidate `i` by `S_j(i) = lam_j * pi_A[i] + (1 - lam_j) * pi_j[i]`. Lower score is better. **`lam` is the weight on the public ranking.** `lam = 1` follows the public ranking. `lam = 0` follows the private ranking. A scalar `lam` passed to `Market.evaluate` is broadcast to every firm.
- Utility is piecewise constant in lambda. Breakpoints are `x / (x + y)` for `x, y` in `1 .. n-1` (`lam_breakpoints`). `lam_actions` returns `0`, `1`, the interval midpoints, and, unless `ties=False`, each breakpoint. `lam_cell` returns the interval of lambdas that behave like a given action.
- Ties in `S` are broken by a fresh random permutation per firm per trial. The integer sort key is `round(score * 1e6) * n + tiebreak`. On these actions the rounded key ties exactly when the rational scores tie.
- Pick order is one random shuffle of the multiset with `k` copies of each firm. On its turn a firm hires its best-scored remaining candidate.
- `U_j` is firm `j`'s expected total value hired. `W = sum_j U_j`. `efficiency = W / W_max`, where `W_max` is the expected value of hiring exactly the true top `ell` candidates.
- Recovery: `overlap = |true top ell ∩ hired|`. Recall is `overlap / ell`. Both sets have size `ell`, so precision equals recall. Jaccard is not used. The public baseline (`Market.public_baseline`) is the top `ell` of the public ranking. That set is the same set the hiring mechanism hires at `lam = 1`.

## Randomness

`Market` draws rankings, tie-breaks, and the pick order once, in `__init__`. Every lambda profile is then scored on those same draws. Pass the same `seed` to recreate a market. `with_private_theta(j, theta)` copies the market and redraws firm `j`'s private ranking from the same underlying Mallows uniforms, so two accuracy levels stay coupled. The copy resets its own score cache. Do not share the spent cache budget across copies.

A profile on the action set is Nash when neither firm can strictly raise its own utility by moving to another action (`gain1 <= 0` and `gain2 <= 0` in `analysis.add_deviation_gains`). A reported gain smaller than `U_se` is a tie, not a real deviation. Exact best responses break utility ties toward the lower lambda. In exp3, `converged` says whether best-response dynamics stopped within `--max-rounds`. It is not a proof that the profile is the only equilibrium.

## Layout

```
src/monoculture/mallows.py    sampler and Kendall tau
src/monoculture/values.py     expected order statistics
src/monoculture/market.py     Market, hiring, welfare, recall
src/monoculture/game.py       lam_breakpoints, lam_actions, lam_cell
src/monoculture/analysis.py   Nash gains on a saved (lam1, lam2) grid
src/monoculture/io.py         results dirs, config.json, CSV helpers
experiments/exp1_exact.py     two firms, full action grid
experiments/exp2_exact.py     shared lambda, symmetric Nash by bisection
experiments/exp3_exact.py     one noisy firm, best-response dynamics
experiments/exp4_blend_kendall.py   Kendall tau of a two-ranking blend, no hiring
plotting/                     reads CSVs, writes results/<name>/figures/
```

Run scripts from the repo root with the venv Python. `make setup` creates `.venv` and installs the package editable. `config.json` next to each CSV records the argparse namespace and a timestamp. The timestamp changes on every run even when the numbers do not.

## Experiments

**exp1, `experiments/exp1_exact.py`.** `n = 10`, `k = 1`, `theta_public = 1`, `theta_private` from 0.5 to 1.0 in steps of 0.01, standard normal values, 10k trials. `summary.csv` is committed. `grid.csv` is gitignored (about 197 MB). Heatmaps and Figure 1 need that grid. `make exp1` regenerates it. Columns include the welfare-maximizing `(lam1_opt, lam2_opt)`, whether it beats both corners, whether that point is Nash, and the Nash profiles.

**exp2, `experiments/exp2_exact.py`.** The saved run is `make exp2`: hire fraction `f = 0.2` so `n = m*k/f`, `m` in {1, 2, 3, 4, 6, 8}, `k = 1`, `theta_public = 1`, `theta_private = 0.5`, 5k trials. Every firm uses the same lambda. The sweep records welfare at every exact shared lambda, then bisects for a symmetric Nash. Writes `results/exp2_exact_fixed_fraction/{sweep,probes,summary}.csv`. Checkpoints in `parts/` let a killed run resume.

**exp3, `experiments/exp3_exact.py`.** Firm 0 is the inaccurate one (`theta_noisy = 0.05`). The other firms have `theta_base = 0.25`. `theta_public = 1`, `k = 1`, `n = 50`, `m` in {2, 3, 4, 6, 8}, 5k trials. Two schemes: `equal`, one shared lambda from `--equal-lams`, and `accuracy_aware`, best-response dynamics started from all-public, one firm at a time on the exact actions. Each scheme is run on coupled markets: `with_p`, and `replaced` (firm 0's private ranking regenerated at `theta_base`). `delta_p = J(replaced) - J(with_p)`. Positive means the inaccurate firm hurt recovery. Checkpoints live in `runs/`. `converged` false means the dynamics did not settle. Do not drop those rows.

**exp4, `experiments/exp4_blend_kendall.py`.** No hiring. Two independent Mallows rankings are blended with the market score, and the metric is Kendall tau distance to the true order. `n = 10`, 10k trials, `theta` from 0.1 to 2.0 in steps of 0.1. Rankings at different thetas share uniforms, one matrix per ranking, including on the diagonal, so the two rankings are independent. `delta` is inversions removed relative to the more accurate ranking (the average of the two when the thetas are equal). Positive means closer to the truth. Ties for the best lambda break toward the lower lambda. `--quick` writes `results/<name>_quick/` and must not overwrite the saved run.

## Running

```bash
make setup
make test
make exp1
make exp2
make exp3
make exp4
make plots
```

`make plots` redraws exp2, exp3, and exp4 from the committed CSVs, then exp1 if `results/exp1_exact/grid.csv` exists. Flags are argparse. Lists are comma-separated.

## Tests

`tests/test_mallows.py` checks infinite theta, that rows are permutations, that mean Kendall tau matches the closed form, and that the full distribution on `n = 4` matches Mallows. `tests/test_market.py` checks the pick order, perfect rankings, the public top-`ell` baseline, symmetric utilities, `with_private_theta`, and decreasing order statistics. `tests/test_game.py` checks the action set and that the market's rounded tie keys match exact rational ties. `tests/test_blend.py` checks the exp4 blend at the endpoints.

## Things that look like bugs and are not

- `pos[:, :ell] < ell` in `public_baseline` counts how many of the true top `ell` candidates sit in the public top `ell`. Columns are candidates in true order.
- Recall uses `picks < ell` because candidate ids below `ell` are exactly the true top `ell`.
- Exact best responses break utility ties toward the lower lambda.
- exp2 skipping a config with `m*k > n` is intentional.
- The insertion sampler's `0 ** 0` at infinite theta (dispersion 0) is 1 in NumPy and is what makes that theta return the true ranking. Leave it.

## Adding an experiment

Copy the shape of `experiments/exp1_exact.py`: argparse, `results_dir`, `save_config`, build a `Market`, score `lam_actions`, write a CSV with `save_csv`. Put the plot in `plotting/`, reading only the CSV through `plotting/common.py`. Add a Makefile target. Keep the README entry to one row. Put interpretation here, not in module docstrings.
