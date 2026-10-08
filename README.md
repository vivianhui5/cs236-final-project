# Blending Public and Private Rankings in Competitive Decision Making

CS236 final project (Aarna Pal-Yadav & Vivian Hui). Simulations extending
Kleinberg & Raghavan, *Algorithmic Monoculture and Social Welfare* (PNAS 2021):
decision makers blend a shared public ranking with their own private ranking
and compete to hire candidates.

## Setup

```bash
make setup      # creates .venv and installs the package (numpy, pandas, matplotlib, pytest)
make test       # sanity tests for the Mallows sampler and the hiring mechanism
```

## Running experiments

Every experiment is a terminal script that writes CSVs to `results/<experiment>/`.
A matching plotting script reads only those CSVs and writes PNGs to
`results/<experiment>/figures/`.

```bash
make exp0       # ~3 min   replicate K&R Fig. 3 (algorithm vs. human, Mallows)
make exp1       # ~1 min   m = 2, sweep (lam1, lam2)
make exp2       # ~2 min   m = 2..8, common lam
make exp3       # ~1 min   one noisy decision maker
make all        # everything
make quick      # tiny versions of all experiments (smoke test, ~20 s)
make plots      # regenerate figures from existing CSVs
```

Each script takes CLI flags (see `--help`) for every parameter, for example:

```bash
.venv/bin/python experiments/exp1_two_dms.py --n 30 --ks 1,2,5 --phi-private 0.6,0.8 --values uniform,pareto
.venv/bin/python plotting/plot_exp1.py
```

Each run also writes the exact parameters it used to `results/<experiment>/config.json`.

## Model

* `n` candidates, indexed `0..n-1` in true order (0 is best). Candidate values
  are i.i.d. draws from `--values` (`uniform`, `gaussian`, `exponential`,
  `pareto`, or deterministic `linear`), sorted.
* Rankings follow a **Mallows model** with `Pr[pi] ∝ phi^{d(pi, pi*)}`, where
  `phi ∈ [0, 1]` and **smaller phi means more accurate**. The public ranking
  uses `phi_public`, and decision maker `j` uses `phi_private[j]`.
  (K&R parameterize by `theta = 1/phi - 1`, where larger means more accurate.
  `monoculture.mallows` converts between the two.)
* Decision maker `j` scores candidates by
  `S_j(i) = lam_j * pi_A[i] + (1 - lam_j) * pi_j[i]` (lower is better), so
  **`lam` is the weight on the public ranking**: `lam = 1` is all-public and
  `lam = 0` is all-private. Ties are broken uniformly at random.
* **Pick order:** a uniformly random arrangement of `k` copies of each decision
  maker, e.g. `112212122112` for `m = 2, k = 6`. On each turn the decision maker
  hires its best-scored remaining candidate.
* **Metrics:**
  * `U_j` is decision maker `j`'s expected total value hired, and `W = sum_j U_j`.
  * `efficiency = W / W_max`, where `W_max` is the value of the true top `mk`.
  * Recovery is `overlap = |true top-ell ∩ hired|` and the Jaccard similarity
    with `ell = mk`. It is compared with the top `mk` of the public ranking
    alone (`jaccard_public_topk`).

### Implementation notes

* **Common random numbers.** A `Market` draws all rankings, tie-breaks and
  pick orders once. Every `lam` profile is then evaluated on the same draws,
  so comparisons such as `W(lam) > W(1)` or best-response checks are not
  dominated by Monte Carlo noise.
* **Rao-Blackwellized values.** Mallows rankings depend only on the true
  order, not on the values. Utilities therefore use the expected order
  statistics `E[value of r-th best]` instead of sampling values per trial.
  This gives the same expectation with lower variance. `values.py` documents it.
* **Equilibria are on the `lam` grid** (`--lam-step`, default 0.05). A profile
  counts as a Nash equilibrium if no decision maker can strictly gain by moving
  to another grid point. Gains smaller than the reported standard errors
  should be read as ties.

## Experiments and outputs

| Script | Question | Key outputs |
|---|---|---|
| `exp0_replicate_kr.py` | Sanity check: reproduce K&R's equilibrium regions | `equilibria.csv`, `equilibrium_regions.png` |
| `exp1_two_dms.py` | H1, H2, H4 with m = 2: welfare over all `(lam1, lam2)`, best responses, Nash vs. optimum | `grid.csv`, `summary.csv`, `heatmaps_*.png`, `summary.png` |
| `exp2_many_dms.py` | H1–H3 as m grows: common `lam` sweep, symmetric Nash, top-mk recovery | `sweep.csv`, `summary.csv`, `sweeps.png`, `summary.png` |
| `exp3_heterogeneous.py` | H5: effect of one noisy decision maker, equal vs. best-response weights | `results.csv`, `deltas.csv`, `delta_p.png`, `best_response_weights.png` |

In Experiment 3 the noisy decision maker is index 0. "Replaced" means its
private ranking is regenerated at `phi_base` from the same random draws, and
`delta_p = J(replaced) - J(with p)`. "Accuracy-aware" means sequential
best-response dynamics on the `lam` grid, starting from all-public. Use
`converged` in `results.csv` to see whether the dynamics reached a fixed point
within `--max-rounds`.

## Layout

```
src/monoculture/   mallows.py  values.py  market.py  game.py  analysis.py  io.py
experiments/       one script per experiment -> results/<exp>/*.csv
plotting/          one script per experiment -> results/<exp>/figures/*.png
tests/             pytest sanity checks
```
