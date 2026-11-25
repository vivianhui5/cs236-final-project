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
- Recall: `overlap = |true top ell ∩ hired|` and `recall = overlap / ell`, the share of the true top `ell` that gets hired. It is the only measure of how well the hires match the true top set; the code and figures say "recall" everywhere. The public baseline (`Market.public_baseline`) is the top `ell` of the public ranking. That set is the same set the hiring mechanism hires at `lam = 1`.

## Randomness

`Market` draws rankings, tie-breaks, and the pick order once, in `__init__`. Every lambda profile is then scored on those same draws. Pass the same `seed` to recreate a market. `with_private_theta(j, theta)` copies the market and redraws firm `j`'s private ranking from the same underlying Mallows uniforms, so two accuracy levels stay coupled. The copy resets its own score cache. Do not share the spent cache budget across copies.

Nash means exact Nash: no firm can strictly raise its utility by moving to another action. Only where no exact Nash exists does an epsilon-Nash stand in: no firm's best deviation gains more than one standard error of that gain. That SE is of the per-trial difference between the deviation and the current action on the same trials, so it is much smaller than `U_se`. `analysis.nash_set` applies this rule; outputs record which kind was used (`nash_kind`, `sym_nash_kind`) and figures draw epsilon-Nash points as gray-filled diamonds (exp1, exp2) or with an "ε" by the best-response point (exp3). Firms that are identical in expectation are scored seat-averaged, so a finite sample cannot make one seat look different from another: in exp1, `u(a, b) = (U1(a, b) + U2(b, a)) / 2`; in exp2, a deviant's utility is averaged over which of the m seats deviates. exp3's firms are not identical, so it does not average seats. Best responses break utility ties toward the lower lambda.

## Layout

```
src/monoculture/mallows.py    sampler and Kendall tau
src/monoculture/values.py     expected order statistics
src/monoculture/market.py     Market, hiring, welfare, recall
src/monoculture/game.py       lam_breakpoints, lam_actions, lam_cell
src/monoculture/analysis.py   best-response curves; nash_set (exact first, else epsilon)
src/monoculture/io.py         results dirs, config.json, CSV helpers
src/monoculture/exact.py      exact K&R binary-game utilities by enumerating all n! rankings
experiments/exp0.py           K&R Figure 3 replication, exact or Monte Carlo
experiments/exp1.py           two firms, every action pair, seat-averaged game
experiments/exp2.py           shared lambda, symmetric Nash by bisection
experiments/exp3.py           one noisy firm, best-response dynamics
experiments/exp4.py           Kendall tau of a two-ranking blend, no hiring
plotting/plot_exp*.py         read the CSVs, write results/<name>/figures/*.png
plotting/style.py             shared fonts, colors, series labels, colormaps, PNG saving
tests/                        sampler, exact enumeration, actions, hiring, and each experiment's core rule
```

Run scripts from the repo root with the venv Python. `make setup` creates `.venv` and installs the package editable. `config.json` next to each CSV records the argparse namespace and a timestamp. The timestamp changes on every run even when the numbers do not.

## Experiments

**exp0, `experiments/exp0.py`.** Replicates K&R Figure 3, the binary game: two firms, one hire each, random pick order, each plays A (all public, `lam = 1`) or H (all private, `lam = 0`). `n = 3`, uniform values, `theta_H` (private, x) and `theta_A` (public, y) from 0 to 4. `u_XY` is a firm's expected value playing X against Y. A corner is an equilibrium when switching does not strictly gain (`AA_is_eq` is `u_AA >= u_HA`). `region` is AA, HH, AA+HH, or AH (neither corner, so the equilibria are one firm on each). `monoculture_harm` is AA an equilibrium with `W_HH > W_AA`.

Two methods, one folder. `--method exact` (the default, about 2 seconds) uses `src/monoculture/exact.py`: it enumerates all `n!` rankings with their Mallows probabilities and computes, per theta, Pr[each candidate is ranked first], E[value of the top], E[value of the second], and E[best value other than candidate e]. Picking first a firm gets its top candidate; picking second it gets its best candidate other than the rival's pick. Under AA the second picker gets the shared ranking's #2. Under AH or HH the rival's pick comes from an independent ranking, so the expectation factors. 100 steps; writes `results/exp0/equilibria.csv` and `config.json`. `--method mc` (about 5 minutes) builds a `Market` per cell with `k = 1` and scores the four corners, seat-averaging `u_AH` and `u_HA`. 40 steps, 100k trials; writes `equilibria_mc.csv` and `config_mc.json` in the same folder. Every MC cell uses seed 0, so the cells share draws and their errors are correlated across the grid.

`plotting/plot_exp0.py` writes `equilibrium_regions.png` (exact, smooth regions, dashed boundaries) and `equilibrium_regions_mc.png` (one block per MC cell, exact boundaries dashed on top), with K&R's region colors and the harm band hatched. On the exact run the harm band is a wedge above the AA boundary, just above the diagonal, widening as theta grows, with AH between the two boundaries. The exact CSV matches the one committed before 55eea2f exactly. MC noise is small: at 100k trials the paired SE of an equilibrium margin is about 0.0005, while one MC grid step (0.1) moves a margin by about 0.0026, so only cells on a boundary can flip. On the diagonal `u_HH = u_AH` exactly and noise picks a side.

**exp1, `experiments/exp1.py`.** Two firms, `n = 10`, `k = 1`, `theta_public = 1`, `theta_private` from 0.5 to 1.0 in steps of 0.01, standard normal values, 10k trials. Every `(lam1, lam2)` action pair is scored on the seat-averaged game, so `U1(a, b) = U2(b, a)` and the two best-response curves mirror each other. `grid.csv` has every profile with `gain1`, `gain1_se`, `gain2`, `gain2_se`, `is_nash`; it is gitignored (about 200 MB) and only the heatmaps need it. `summary.csv` is committed and drives `welfare.png` and `summary.png`: the overall optimum `(lam1_opt, lam2_opt)`, the symmetric optimum `lam_sym_opt` and the highest-welfare symmetric Nash `lam_sym_nash`, each with `_lo`/`_hi`, the range of neighboring actions whose outcomes are identical in every trial. `W_opt_intervals` is the optimum without tie actions.

On the saved run the blend beats both corners at every accuracy, and all-public is never Nash. Every accuracy has an exact Nash (1 to 112 profiles). The symmetric optimum puts about 0.63 on public at `theta_private = 0.5`, falls to about 0.56 by 0.65, and drops to about 0.46 from 0.71 on. The symmetric Nash is exact at 48 of 51 accuracies; at 0.51, 0.90, and 0.91 only an epsilon-Nash exists, and it equals the optimum. Wherever the symmetric Nash differs from the optimum it puts more weight on public, never less. That happens at most accuracies up to 0.64, a step or two above the optimum with a welfare loss under 1 SE, and at every accuracy from 0.71 to 0.89, where the Nash stays at 0.52 to 0.56 against an optimum of about 0.46 and the loss grows from 0.1 to 2.8 SEs. Welfare over all-public is +3.4% at 0.5, +6.3% at 0.7, and +10.3% at 1.0. Recall at the optimum rises from 0.68 to 0.74, against 0.66 for the public top 2. Tie actions never raise the welfare optimum by more than 0.05 SE, so the optimum is not a knife-edge artifact.

**exp2, `experiments/exp2.py`.** Every firm uses the same lambda. Defaults are the saved run, so `make exp2` passes no flags: hire fraction `f = 0.2`, so `n = m*k/f`; `m` in {1, 2, 3, 4, 6, 8}, `k = 1`, `theta_public = 1`, `theta_private = 0.5`, 5k trials. `--fixed-n N` uses pool size `N` for every `m` instead and writes `results/exp2_fixed_n/`. The sweep scores every shared lambda action. Then it bisects for a symmetric Nash: `BR(lam)` is the best action for one firm while the other `m - 1` stay at `lam`, with the deviant's utility averaged over which seat deviates. `BR(lam) - lam` is at least 0 at the bottom of the action list and at most 0 at the top, so bisection on its sign over the sorted actions finds where it crosses, in about log2(actions) probes. It starts from `lam_opt` and stops at the first exact Nash. A probe is exact Nash when its best response is the shared lambda itself or gains at most 1e-12: the stay and deviate utilities are averaged in different orders, so an exact tie shows up as a ~1e-17 gain. The highest-welfare exact Nash among the probes is reported; with none, the highest-welfare epsilon-Nash; `nash_kind` is `exact`, `epsilon`, or `none`. If the search narrows to two adjacent actions with neither Nash, the best response jumps across the diagonal there and `bracket_lo`, `bracket_hi` record the pair. Bisection finds at most one crossing, so other symmetric equilibria can exist. Writes `results/exp2/{sweep,probes,summary}.csv`. Checkpoints in `parts/` (gitignored) let a killed run resume.

On the saved run the shared optimum beats both corners at every `m` (by 3 to 17 SEs) and all-public is never Nash. `lam_opt` is about 0.63 for `m` = 1 and 2, and 0.56 to 0.58 for `m` = 3 to 8. The gain over all-public shrinks from 3.9% at `m = 2` to 0.6% at `m = 8`. Every `m` has an exact symmetric Nash. It equals `lam_opt` at `m = 1` and sits above it everywhere else (more weight on public): 0.71 at `m = 2` (matching exp1's 0.70 at `theta_private = 0.5`), then 0.61 to 0.64 for `m` = 3 to 8, each with a welfare shortfall under 1 SE. Recall at `lam_opt` beats the public top `m*k` at every `m`, by 0.5 to 2.2 points.

**exp3, `experiments/exp3.py`.** Firm 0 is the noisy one (`theta_noisy = 0.05`). The other firms have `theta_base = 0.5`, accurate enough that blending pays. `theta_public = 1`, `k = 1`, `n = 50`, `m` in {2, 3, 4, 6, 8}, 5k trials. Two schemes: `equal`, every firm on one shared lambda from `--equal-lams`, and `best_response`, dynamics started from all-public that move one firm at a time to its best exact action. A firm moves only on a strict improvement (beyond 1e-12 rounding), so a settled profile is an exact Nash. If the dynamics still move after `--max-rounds`, they continue for up to as many rounds with epsilon moves (gain more than one SE of that gain); a profile that settles then is an epsilon-Nash. `nash_kind` in `results.csv` is `exact`, `epsilon`, or `none`; do not drop `none` rows. The firms are not identical, so seats are not averaged. Each scheme runs on coupled markets: `with_p`, and `replaced` (firm 0's private ranking regenerated at `theta_base` from the same uniforms). `delta_p = recall(replaced) - recall(with_p)` in `deltas.csv` is the recall lost to the noisy firm; positive means it lowered recall. Checkpoints live in `runs/` (gitignored). `plotting/plot_exp3.py` writes `harm.png`.

On the saved run, best response beats all-public on recall at every `m`, even with the noisy firm present: +0.6 points at `m = 2`, +1.1 to +1.35 at `m` = 3 to 6, and +1.0 at `m = 8` (welfare +0.4 to +0.6%). Every shared lambda below 0.75 is worse than all-public, and 0.75 only edges above it from `m = 6`. With one shared lambda the noisy firm costs recall, and the cost shrinks as `m` grows: from 19.5 points at `m = 2` to 5.4 at `m = 8` with `lambda = 0`, and from 7.4 to 0.7 with `lambda = 0.75`. Under best response it costs 1.5 points at `m = 2`, falling to 0.2 at `m = 8`. The noisy firm protects the others by its own choice: it puts 0.98 on the public ranking, against 0.56 to 0.72 for the same seat with a normal ranking. The other firms average 0.63 to 0.72 and lean slightly more on public when the noisy firm is there (up to 0.04 more at `m` = 3 and 4). Every best-response run settles at an exact Nash within 4 rounds except `with_p` at `m = 4`, which cycles through all 10 exact rounds and settles as an epsilon-Nash in round 11. The earlier run with `theta_base = 0.25` (commit 113de41) had best response level with all-public rather than above it.

**exp4, `experiments/exp4.py`.** No hiring. Two independent Mallows rankings are blended with the market score, and the metric is Kendall tau distance to the true order. `n = 10`, 10k trials, `theta` from 0.1 to 2.0 in steps of 0.1. Rankings at different thetas share uniforms, one matrix per ranking, including on the diagonal, so the two rankings are independent. `delta` is inversions removed relative to the more accurate ranking (the average of the two when the thetas are equal). Positive means closer to the truth. Ties for the best lambda break toward the lower lambda. `plotting/plot_exp4.py` writes `blend.png` (three panels), plus `blend_best.png` and `blend_best_vertical.png` (only the best-lambda panels, side by side and stacked), drawing ranking 1 as the public ranking (`theta_pub`, x) and ranking 2 as the private one (`theta_priv`, y), lower triangle only. `--quick` writes `results/<name>_quick/` and must not overwrite the saved run.

On the saved run, equal weight (`lambda = 0.5`) on two equally accurate rankings removes 4% of the reference inversions at `theta = 0.1` and 15 to 21% from 0.4 up to 2.0 (+0.84 inversions at 0.1, +1.47 at 1.0, +0.82 at 2.0, each many SEs). Equal weight keeps helping while the accuracies are close (at `theta` 1.0 and 0.7 it removes 0.51) and hurts once they are far apart: at 1.0 and 0.1 it adds 4.6 inversions, and the best lambda there is 1, the better ranking alone. The black line in panel (a) of `blend.png` is where equal weight breaks even. At the best lambda the blend never does worse than the better ranking (up to 21% better), with the weight shifted toward the better ranking as the gap grows. On the diagonal the best lambda wanders between 0.46 and 0.53, within noise of an equal blend.

## Running

```bash
make setup
make test
make exp0
make exp1
make exp2
make exp3
make exp4
make plots
```

`make` is not installed on the Windows machine this was developed on. There, run the same commands the Makefile runs with `.venv/Scripts/python` (the Makefile picks that path itself when `make` exists). `make plots` redraws every figure from the committed CSVs. The exp1 heatmaps are skipped when `results/exp1/grid.csv` is missing. Flags are argparse. Lists are comma-separated.

## Tests

`tests/test_exact.py` checks the exact Mallows pmf and that exact binary-game utilities match Monte Carlo on `n = 4`. `tests/test_mallows.py` checks infinite theta, that rows are permutations, that mean Kendall tau matches the closed form, that shared uniforms never raise any trial's Kendall tau as theta rises, and that the full distribution on `n = 4` matches Mallows. `tests/test_market.py` checks the pick order, perfect rankings, the public top-`ell` baseline, symmetric utilities, `with_private_theta`, decreasing order statistics, and hiring against a plain-Python reference with exact rational scores. `tests/test_game.py` checks the action counts and that the market's rounded keys group scores exactly like rational arithmetic, up to `n = 50`. `tests/test_exp1.py` checks the seat-averaged game. `tests/test_exp2.py` checks the seat-averaged deviation and the exact-Nash tie rule. `tests/test_exp3.py` checks the move rule in both phases. `tests/test_blend.py` checks the exp4 blend at the endpoints. `pytest` and `python -m pytest` both work from the repo root.

## Things that look like bugs and are not

- `pos[:, :ell] < ell` in `public_baseline` counts how many of the true top `ell` candidates sit in the public top `ell`. Columns are candidates in true order.
- Recall uses `picks < ell` because candidate ids below `ell` are exactly the true top `ell`.
- Exact best responses break utility ties toward the lower lambda.
- exp2 skipping a config with `m*k > n` (only possible with `--fixed-n`) is intentional.
- exp2 treats a probe whose deviation gain is at most 1e-12 as exact Nash. The stay and deviate utilities are averaged in different orders, so an exact tie comes out as about 1e-17. A strict `gain <= 0` test missed real equilibria.
- exp4's equal weight is `lambda = 0.5`, a tie action: whenever two candidates' rank sums are equal, the random tie-break decides.
- exp3's `replaced` run at `m = 8` cycles between two profiles for every exact round. That is the dynamics, not a bug; it settles as an epsilon-Nash.
- The insertion sampler's `0 ** 0` at infinite theta (dispersion 0) is 1 in NumPy and is what makes that theta return the true ranking. Leave it.

## Adding an experiment

Copy the shape of `experiments/exp1.py`: argparse, `results_dir`, `save_config`, build a `Market`, score `lam_actions`, write a CSV with `save_csv`. Put the plot in `plotting/`, reading only the CSV, with its look from `plotting/style.py`. Add a Makefile target. Keep the README entry to one row. Put interpretation here, not in module docstrings.
