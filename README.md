# cs236 final project

Firms blend a public ranking with their own private ranking, then hire. Extends Kleinberg & Raghavan, *Algorithmic Monoculture and Social Welfare* (2021).

- n candidates, index 0 is best. Experiments use standard normal skills. Other options: `uniform`, `exponential`, `pareto`, `linear`
- Rankings are Mallows with accuracy `theta`, as in K&R. Larger `theta` is closer to the true ranking. `theta = 0` is a uniform permutation. `--ranking rum` uses a Gaussian random utility model instead: `y = theta * skill / scale + N(0, 1)`, same accuracy direction, and writes `results/<name>_rum/`. `make rum` reruns every experiment that way
- Score: `S = lam * public_rank + (1 - lam) * private_rank` (lower is better). `lam = 1` is all public, `lam = 0` is all private
- Ties broken at random. Pick order is a random shuffle of k copies of each firm, e.g. `112212122112`
- `W` = total value hired. Jaccard = overlap of the hired set with the true top `m*k`, vs the public ranking's own top `m*k`
- Utilities use expected order stats (same mean as resampling values, less noise)
- One `Market` draws rankings once, so every `lam` is scored on the same draws

## layout

- `src/monoculture/` — Mallows sampler, values, hiring, best response
- `experiments/exp0_replicate_kr.py` — K&R fig 3, algorithm vs human, exact by default (uniform values, `n = 3`). `results/exp0_replicate_kr/equilibria.csv`
- `experiments/exp1_two_dms.py` — m = 2, full `(lam1, lam2)` grid. `grid.csv`, `summary.csv`
- `experiments/exp1_video.py` — same grid while private accuracy rises from about 0.111 to 1. `heatmap.gif`
- `experiments/exp2_many_dms.py` — m up to 8, one shared `lam`. `sweep.csv`, `summary.csv`
- `make exp2-fractions` — fixed hired fractions 10%, 20%, 50%, with `n=m*k/fraction`, m in {1,2,3,4,6,8}, k in {1,3}; writes separate CSVs and four chart matrices in `results/exp2_fixed_fraction/`. Rows are fractions; columns are k and accuracy settings. Colors identify m and legends include n. Uses the original fixed Mallows accuracies as n changes; this controls hiring fraction, not normalized ranking error. Custom runs: `.venv/bin/python experiments/exp2_many_dms.py --hire-fractions 0.1,0.2,0.5 --ms 1,2,3,4,6,8`, then `.venv/bin/python plotting/plot_exp2_fixed_fraction.py`. Fractions requiring noninteger pools are rejected rather than rounded.
- `experiments/exp3_heterogeneous.py` — one less accurate firm (index 0). `results.csv`, `deltas.csv`. `delta_p = J(replaced) - J(with that firm)`
- `experiments/exp4_blend_kendall.py` — two Mallows rankings, no hiring. Kendall tau to the true order on a `(θ₁, θ₂)` grid, at `λ = 0.5` and at the best `λ`. `grid.csv`, `summary.csv`. `make exp4`
- `plotting/` — reads those csvs, writes `results/<exp>/figures/`
- `tests/`

## run

- `make setup` — venv + install
- `make test`
- `make exp0` (~1 s), `make exp1` (~1 min), `make exp1-video`, `make exp2` (~2 min), `make exp3` (~1 min)
- `make all`, `make quick`, `make plots`
- `python experiments/exp1_two_dms.py --help` for flags. Each run writes `results/<exp>/config.json`
