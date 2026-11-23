# CS236 final project

Aarna Pal-Yadav and Vivian Hui. Simulations for "Blending Public and Private Rankings in Competitive Decision Making." The precedent is Kleinberg and Raghavan, "Algorithmic Monoculture and Social Welfare" (PNAS 2021). K&R give each firm a binary choice: use the shared algorithm, or use its own noisier independent ranking. This project lets each firm blend the two and choose the weight.

The repo is a simulation library plus one script per experiment. Experiments write CSVs. Plot scripts only read those CSVs. There are no notebooks.

## Question

Firms hire from one pool. Every candidate has a latent skill that is worth the same to every firm. Each firm sees a shared public ranking (a screening tool, more data, more accurate) and its own private ranking (less data, noisier, independent). The project asks:

1. Can a firm get a better hire by mixing the public ranking with its worse private ranking?
2. If every firm picks its own mixture, is total welfare higher than when everyone follows the public ranking? Is the welfare-maximizing mixture a Nash equilibrium?
3. As more independent private rankings are added, does the set of hires recover the true top candidates better than the public ranking alone? How much does one very noisy firm hurt that?

An LLM-leaderboard version of the same question (public leaderboard vs private evals) is motivation only. Every experiment here is synthetic.

## Model

- `n` candidates, indexed `0 .. n-1` in true order. Index 0 is the best. `m` firms each hire `k` candidates. Require `n >= m*k`. `ell = m*k` is the number of hires and the size of the "true top" set.
- Candidate values are i.i.d. from `--values`. Experiment scripts default to standard `gaussian`. Other options: `uniform` on [0, 1], `exponential` rate 1, `pareto` shape 2 (shifted to min 1), or deterministic `linear` from 1 down to 0. The Mallows model only uses the order, so utilities use the expected order statistics of that distribution (`src/monoculture/values.py`). Same expectation as redrawing values every trial, lower variance. Do not "fix" this by sampling values inside the loop.
- A ranking is a Mallows draw centered on the true order, parameterized by accuracy `theta >= 0` as in K&R. Larger theta is closer to the true ranking. `theta = 0` is uniform over permutations. `theta = inf` is the true ranking. K&R write `Pr[pi] ∝ phi ** (-kendall_tau)` with `phi = 1 + theta > 1`. The sampler inserts with dispersion `1 / (1 + theta)`. The public ranking has `theta_public`. Firm `j` has `theta_private[j]`. The proposal assumes the public ranking is more accurate (`theta_public > theta_private`).
- `--ranking rum` replaces that draw with a Gaussian random utility model and keeps the same accuracy parameter. Candidate `i` with latent skill `v_i` is scored `y_i = theta * v_i / s + ε_i`, `ε_i ~ N(0, 1)`, and the ranking is the order of `y` (higher is better). `s` is the scale of one skill draw: 1 for gaussian and exponential, `1/√12` for uniform and linear, and the Lomax(2) interquartile range divided by the standard-normal interquartile range for pareto. `theta = 0` is a uniform ranking. `theta = inf` is the true order of `v`. The same standard normals are reused when theta changes. Runs write `results/<name>_rum/` and leave the Mallows CSVs in place.
- Stored rankings are position arrays. `pos[t, i]` is the rank of candidate `i` in trial `t`, and 0 means ranked first. `pos[t, 0] == 0` means the true best candidate is ranked first. It is not a list of candidates in ranked order. `np.argsort(pos, axis=1)` turns it into that list.
- Firm `j` scores candidate `i` by `S_j(i) = lam_j * pi_A[i] + (1 - lam_j) * pi_j[i]`. Lower score is better. **`lam` is the weight on the public ranking.** `lam = 1` is "follow the public ranking." `lam = 0` is "follow my private ranking." The proposal's prose sometimes says the opposite. The formula and this code are the source of truth. A scalar `lam` passed to `Market.evaluate` is broadcast to every firm.
- Ties in `S` are broken by a fresh random permutation per firm per trial. The integer sort key is `round(score * 1e6) * n + tiebreak`. On the 0.05 and 0.01 lambda grids the score gaps are much larger than `1e-6`, so this does not merge distinct scores.
- Pick order is one random shuffle of the multiset with `k` copies of each firm, for example `112212122112` when `m = 2` and `k = 6`. It is not "flip a coin each turn" and it is not a snake draft. On its turn a firm hires its best-scored remaining candidate.
- `U_j` is firm `j`'s expected total value hired. `W = sum_j U_j`. `efficiency = W / W_max`, where `W_max` is the expected value of hiring exactly the true top `ell` candidates.
- Recovery: `overlap = |true top ell ∩ hired|`. Jaccard is `overlap / (2*ell - overlap)`, which is `|A ∩ B| / |A ∪ B|` because both sets have size `ell`. The public baseline (`Market.public_baseline`) is the top `ell` of the public ranking, not the hiring mechanism run at `lam = 1`. Those two sets coincide, and a test checks that.

## Randomness and equilibria

`Market` draws rankings, tie-breaks, and the pick order once, in `__init__`. Every lambda profile is then scored on those same draws. Comparisons like `W(lam) - W(1)` are not swamped by Monte Carlo noise. Pass the same `seed` to recreate a market. `with_private_theta(j, theta)` copies the market and redraws firm `j`'s private ranking from the same underlying draws (Mallows uniforms, or standard normals for the Gaussian RUM), so two accuracy levels stay coupled. Experiment 1-video uses this so the heatmap moves instead of flickering. The copy resets its own score cache. Do not share the spent cache budget across copies.

Equilibria are on the lambda grid (`--lam-step`, default 0.05). A profile is Nash when neither firm can strictly raise its own utility by moving to another grid point (`gain1 <= 0` and `gain2 <= 0` in `analysis.add_deviation_gains`). A reported gain smaller than `U_se` is a tie, not a real deviation. `best_response_dynamics` walks firms in order and moves a firm only when the move strictly helps. `converged` in experiment 3 says whether that walk stopped within `--max-rounds`. It is not a proof that the profile is the only equilibrium.

## Layout

```
src/monoculture/mallows.py    sampler and Kendall tau, in accuracy theta
src/monoculture/rum.py        Gaussian random utility rankings, same accuracy theta
src/monoculture/values.py     expected order statistics
src/monoculture/market.py     Market, hiring, welfare, Jaccard
src/monoculture/game.py       lam_grid, best_response, best_response_dynamics
src/monoculture/exact.py      exact two-firm A/H utilities by enumerating rankings (exp0)
src/monoculture/analysis.py   Nash gains on a saved (lam1, lam2) grid
src/monoculture/io.py         results dirs, config.json, CSV helpers
experiments/exp*.py           one script per experiment, writes results/<name>/*.csv
plotting/plot_exp*.py         reads those CSVs, writes results/<name>/figures/
tests/                        sampler distribution and hiring invariants
```

Run scripts from the repo root with the venv Python so `monoculture` and `plotting/common.py` both import. `make setup` creates `.venv` and installs the package editable. `config.json` next to each CSV records the argparse namespace and a timestamp. The timestamp changes on every run even when the numbers do not.

## Experiments

Defaults below are what the scripts run with no flags. `results/` currently holds one full run of experiments 0 through 3 at those defaults.

**exp0, `experiments/exp0_replicate_kr.py`.** Replicates K&R Figure 3 for the Mallows model, matching their setup: `n = 3`, two firms, `k = 1`, values uniform on [0, 1] (K&R Materials and Methods), theta grid 0 to 4 in 100 steps. Each firm plays only `lam = 1` (algorithm, A) or `lam = 0` (human, H). The default `--method exact` enumerates all `n!` rankings (`src/monoculture/exact.py`), like K&R's symbolic sympy computation, so there is no Monte Carlo noise and it takes about a second. `--method mc` uses `Market` instead (default grid 40, 100k trials, about 3 minutes). Region labels don't change under shifting or positively scaling values, so Uniform[0, 1] and Uniform[-√3, √3] give the same figure. Gaussian values do not. `equilibria.csv` has `u_AA`, `u_AH`, `u_HA`, `u_HH`, the welfares, and `region` in `{HH, AH, AA, AA+HH}`. `monoculture_harm` is true when AA is an equilibrium and `W(AA) < W(HH)`. The plot copies K&R's styling. The hatched band is `monoculture_harm`. Dashed `H*` is where a firm facing H is indifferent, which is exactly `theta_A = theta_H`. Dashed `A*` is where a firm facing A is indifferent (K&R Eq. 6) and is the top of the AH band. A correct run shows HH below the diagonal, the AH band between the two dashed lines (reaching `theta_A = 4` near `theta_H = 3.6`), and the harm band just above `A*`.

**exp1, `experiments/exp1_two_dms.py`.** The main two-firm picture. `n = 20`, `k` in {1, 3}, `theta_public` in {1, 0.429}, `theta_private` in {0.667, 0.429, 0.25, 0.111} but rows with `theta_private >= theta_public` are skipped unless `--allow-private-better`, standard normal values, lambda step 0.05, 10k trials. `grid.csv` is every `(lam1, lam2)` with `U1`, `U2`, `W`, Jaccard, standard errors, `gain1`, `gain2`, `is_nash`. `summary.csv` has, per config, `W_public`, `W_private`, the welfare-maximizing `(lam1_opt, lam2_opt)`, whether it beats both corners (`opt_beats_both`), whether that point is itself Nash, the symmetric optimum, the list of Nash profiles, and Jaccard against `jaccard_public_topk`.

Heatmaps (`figures/heatmaps_<values>_k<k>_pub<theta>.png`): one column per `theta_private`. x is `lam1`, y is `lam2`. Top row is W, bottom row is Jaccard. Yellow is high. The solid white curve is firm 1's best response to each `lam2`. The dashed white curve is firm 2's best response to each `lam1`. A red circle is a crossing, i.e. a Nash equilibrium. An orange star is the welfare maximum. A circle with the star on top of it means those two points are the same grid cell. Corners: (0, 0) is both private, (1, 1) is both public. `summary.png` collapses this. Top: welfare divided by all-public welfare. Middle: best symmetric lambda, which falls as private accuracy rises. Bottom: best Jaccard versus the public ranking's own top `m*k` (dashed).

On the default normal, `k = 1`, `theta_public = 1` run, the welfare-max and the Nash sit together at (0.55, 0.55) when `theta_private = 0.667`. At `theta_private = 0.429` the Nash is (0.7, 0.7) and the star is (0.70, 0.65); at 0.25 the Nash is (0.9, 0.9) and the star is (0.80, 0.85). Both land on (1, 1) at `theta_private = 0.111`. Welfare gains over all-public are about 3.5, 1.6, and 0.4 percent at private accuracy 0.667, 0.429, and 0.25, and zero at 0.111. Jaccard of the best blend is above the public top-`ell` at 0.667 and 0.429, and tied with it once the private ranking is less accurate.

**exp1-video, `experiments/exp1_video.py`.** Same two-firm welfare heatmap, but `theta_private` moves from about 0.111 up to 1 across 41 frames. Those frames are `theta = 1/phi - 1` for `phi = 0.90, 0.89, ..., 0.50`. Defaults: `n = 20`, `k = 1`, `theta_public = 1`, lambda step 0.05. Every heatmap cell has its own 10k trials. A trial draws 20 skills from N(0, 1), sorts them so index 0 is the best this trial, and draws fresh Mallows rankings around that order. Hired candidates are paid their drawn skills. Cells do not share trials. No best-response curves. Red circle is Nash, orange star is max W, and the lines are their paths from the start of the sweep. The color scale is fixed for every frame. Its low and high are the min and max welfare on the frame that contains the overall maximum (private accuracy 1), so later frames are not all one color. Cells below that floor share the bottom color. `experiments/exp1_video.py --shared` writes `results/exp1_video_shared/` instead: skills stay at the expected normal for each rank, and every weight is scored on one set of trials. Plot it with `python plotting/plot_exp1_video.py exp1_video_shared`. The color scale rule is the same. The other experiments still use expected skills and shared trials. `grid.csv` and `summary.csv` hold every frame. `plotting/plot_exp1_video.py` writes `figures/heatmap.gif` at 5 fps plus `frame_start.png` and `frame_end.png`. There is no ffmpeg in this environment, so the animation is a GIF via Pillow. `make exp1-video`.

**exp2, `experiments/exp2_many_dms.py`.** `m` in {2, 3, 4, 6, 8}, `n = 50`, `k` in {1, 3}, `theta_public = 0.429`, `theta_private` in {0.25, 0.111}, standard normal values, 5k trials. Every firm is forced to use the same lambda. The sweep does not search mixed profiles. For each shared lambda it also computes one firm's best unilateral deviation, which is enough to mark symmetric Nash equilibria (`is_symmetric_nash`, open circles on `sweeps.png`). `summary.csv` compares all-public (`lam = 1`), all-private (`lam = 0`), and the best shared lambda (`lam_opt`). On the default run `opt_beats_both` is true in every row. All-private is always worse than all-public. `lam_opt` is about 0.45 to 0.65 when private accuracy is 0.25 and about 0.75 to 0.85 when it is 0.111. The symmetric Nash is that same lambda about half the time and a step or two closer to 1 otherwise. The welfare gap between them is on the order of `W_se`.

**exp3, `experiments/exp3_heterogeneous.py`.** Firm 0 is the inaccurate one (`theta_noisy`, default 0.0526). The other `m - 1` firms have `theta_base = 0.25`. `theta_public = 0.429`, `k = 1`, `n = 50`, `m` in {2, 3, 4, 6, 8}. Two schemes: `equal`, one shared lambda from `--equal-lams`, and `accuracy_aware`, best-response dynamics started from all-public. Each scheme is run twice on coupled markets: `with_p`, and `replaced` (firm 0's private ranking regenerated at `theta_base`). `delta_p = J(replaced) - J(with_p)` in `deltas.csv`. Positive means the inaccurate firm hurt recovery. The default run has `delta_p` shrinking in `m`, and much smaller under best response than under equal weights, because the inaccurate firm puts a high lambda on the public ranking (see `best_response_weights.png`). `converged` is false for at least one replaced `m = 8` run. Do not drop those rows. Say the dynamics did not settle.

**exp4, `experiments/exp4_blend_kendall.py`.** No hiring. Two independent Mallows rankings are blended with the same score as the market, `S = lam * rank_1 + (1 - lam) * rank_2`, and the metric is Kendall tau distance of that blend to the true order. `n = 20`, 10k trials, `theta` from 0.1 to 2.0 in steps of 0.1, lambda step 0.01. The floor matches the newest exp1-video sweep (private theta 0.10 to 0.99). The ceiling is 2 rather than K&R's 4: at `n = 20` a ranking with `theta = 2` already has about 9 expected inversions out of 190, and `theta = 4` is about 4.6. `theta = 0` is left out because a uniform permutation makes equal-weight blending look like a large loss and flattens the color scale; the experiments never use it except as the corner of the `n = 3` replication. Rankings at different thetas share uniforms, one matrix per ranking, including on the diagonal, so the two rankings are independent. `delta` is inversions removed relative to the more accurate ranking (the average of the two when the thetas are equal). Positive means closer to the truth. `grid.csv` has every lambda. `summary.csv` keeps `lam = 0.5` and the lambda with the lowest tau. Ties break toward the lower lambda.

On the default run the diagonal (equal accuracy) removes about 9% of the reference inversions at `theta = 0.1` and about 22–23% from `theta = 0.4` up through 2. That is +6.6 inversions at 0.1, +4.1 at 1.0, and +2.0 at 2.0, each many times its standard error. Equal weight keeps helping while the thetas differ by about 0.3 or less (near the exp1 pair `theta` 0.7 and 1.0, `delta` is +1.4). Past a gap of about 0.8 it hurts; at (0.1, 1.0), which is the exp1 case where the welfare optimum was all-public, equal weight adds about 22 inversions and the best lambda is 0, with gain 0. The best lambda is nonnegative everywhere. It still helps off the diagonal when the accuracies are moderately different, with the weight shifted toward the better ranking. On the diagonal the reported best lambda wanders between about 0.46 and 0.51. Those gaps are smaller than the standard error, so equal accuracy is an equal blend. `make exp4` takes about 15 minutes at the 0.01 lambda step. `make quick` does not run it.

## Hypotheses, and what the default runs say

- H1. Some lambda vector beats both all-public and all-private. Supported when private rankings are only somewhat less accurate than the public one. Not supported once they are much less accurate (`theta_public = 1`, `theta_private = 0.111`): the best point is all-public.
- H2. The welfare-maximizing weights need not be a Nash equilibrium. Supported in exp1. The equilibrium, when it differs, puts more weight on the public ranking than the star. Many of those gaps are within simulation error.
- H3. Blending recovers the true top `ell` better than the public top `ell`. Supported, and the gap grows with `m` in exp2.
- H4. The optimal weight on the private ranking falls as that ranking gets noisier. Supported. In this code's sign convention that is "optimal lambda rises toward 1."
- H5. One very noisy firm matters less as `m` grows. Supported in exp3, for both Jaccard and welfare.

## Running

```bash
make setup
make test
make exp0          # ~1 s exact, ~3 min with --method mc
make exp1          # ~1 min
make exp1-video    # independent trials per cell, writes the gif
make exp2          # ~2 min
make exp3          # ~1 min
make exp4          # ~15 min
make rum           # experiments 0–4 and the exp1 video, Gaussian RUM, results/<name>_rum
make quick         # tiny versions of exp0-3 only, overwrites their CSVs
```

`make quick` overwrites `results/exp0` through `results/exp3`. It does not run the video. Do not run it if those CSVs are the numbers being cited.

Flags are argparse on each script. Lists are comma-separated: `--ks 1,3`, `--theta-private 0.25,0.111`, `--values uniform,pareto`. After changing a CSV, rerun the matching `plotting/plot_exp*.py`. Plot scripts fail with a clear message if the CSV is missing.

## Tests

`tests/test_mallows.py` checks infinite theta, that rows are permutations, that mean Kendall tau matches the closed form, and that the full distribution on `n = 4` matches Mallows. `tests/test_market.py` checks the pick order has `k` turns per firm, perfect rankings hire the true top, all-public hires the public top `ell`, symmetric firms get equal utility, `with_private_theta` matches a fresh market with the same seed, and order statistics are decreasing. `tests/test_exact.py` checks the exact solver against `Market` at `n = 4` and that equal accuracy makes a firm facing H indifferent. The `n = 4` test draws 200k permutations and is the slow one. It is still under a few seconds.

## Things that look like bugs and are not

- `pos[:, :ell] < ell` in `public_baseline` counts how many of the true top `ell` candidates sit in the public top `ell`. It is correct because columns are candidates in true order.
- Jaccard uses `picks < ell` because candidate ids below `ell` are exactly the true top `ell`.
- `best_response` breaks utility ties toward the lower lambda (more weight on the private ranking).
- exp0 averages the two seats, `(u of firm 0 playing A against H + u of firm 1 playing A against H) / 2`, so the label of "firm 0" does not matter.
- exp2 skipping a config with `m*k > n` is intentional.
- The insertion sampler's `0 ** 0` at infinite theta (dispersion 0) is 1 in NumPy and is what makes that theta return the true ranking. Leave it.

## Adding an experiment

Copy the shape of `experiments/exp1_two_dms.py`: argparse, `results_dir`, `save_config`, build a `Market`, write a CSV with `save_csv`. Put the plot in `plotting/`, reading only the CSV through `plotting/common.py`. Add a Makefile target. Keep the README entry to one bullet. Put interpretation here, not in module docstrings.
