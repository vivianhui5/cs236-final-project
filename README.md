# cs236 final project

Firms blend a public ranking with their own private ranking, then hire. Extends Kleinberg & Raghavan, *Algorithmic Monoculture and Social Welfare* (2021).

- n candidates, index 0 is best. Values: `uniform`, `gaussian`, `exponential`, `pareto`, `linear`
- Rankings are Mallows. `phi` in [0, 1], smaller = more accurate. K&R use `theta = 1/phi - 1` (larger = more accurate)
- Score: `S = lam * public_rank + (1 - lam) * private_rank` (lower is better). `lam = 1` is all public, `lam = 0` is all private
- Ties broken at random. Pick order is a random shuffle of k copies of each firm, e.g. `112212122112`
- `W` = total value hired. Jaccard = overlap of the hired set with the true top `m*k`, vs the public ranking's own top `m*k`
- Utilities use expected order stats (same mean as resampling values, less noise)
- One `Market` draws rankings once, so every `lam` is scored on the same draws

## layout

- `src/monoculture/` — Mallows sampler, values, hiring, best response
- `experiments/exp0_replicate_kr.py` — K&R fig 3, algorithm vs human. `results/exp0_replicate_kr/equilibria.csv`
- `experiments/exp1_two_dms.py` — m = 2, full `(lam1, lam2)` grid. `grid.csv`, `summary.csv`
- `experiments/exp1_video.py` — same grid while private noise goes from 0.9 to 0.5. `heatmap.gif`
- `experiments/exp2_many_dms.py` — m up to 8, one shared `lam`. `sweep.csv`, `summary.csv`
- `experiments/exp3_heterogeneous.py` — one noisy firm (index 0). `results.csv`, `deltas.csv`. `delta_p = J(replaced) - J(with noisy firm)`
- `plotting/` — reads those csvs, writes `results/<exp>/figures/`
- `tests/`

## run

- `make setup` — venv + install
- `make test`
- `make exp0` (~3 min), `make exp1` (~1 min), `make exp1-video`, `make exp2` (~2 min), `make exp3` (~1 min)
- `make all`, `make quick`, `make plots`
- `python experiments/exp1_two_dms.py --help` for flags. Each run writes `results/<exp>/config.json`
