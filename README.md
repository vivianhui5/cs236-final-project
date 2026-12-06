# Blending public and private rankings

Aarna Pal-Yadav and Vivian Hui. Code for the CS236 final project.

Firms hire from one pool. Every candidate has a latent skill that is worth the same to every firm. Each firm sees a shared public ranking and its own noisier private ranking, and chooses how to blend them.

This extends Kleinberg and Raghavan, *Algorithmic Monoculture and Social Welfare* (PNAS 2021). In that paper each firm uses the public ranking or its private ranking. Here each firm picks a weight on the public ranking. Rankings are Mallows draws. The weight ranges over every distinct blend behavior, so results hold for every weight in [0, 1].

The paper and the figures say "decision maker"; the code and CSV columns say "firm". They mean the same thing.

## Model

- `n` candidates, indexed `0 .. n-1` in true order. Index 0 is best. `m` firms each hire `k` candidates, with `n >= m*k`. `ell = m*k` is the number of hires.
- Skills are i.i.d. Standard normal is the default. Utilities use the expected order statistics of the chosen distribution (`src/monoculture/values.py`), which has the same mean as redrawing skills every trial.
- A ranking is a Mallows draw centered on the true order, with accuracy `theta >= 0`. Larger `theta` is closer to the truth. `theta = 0` is a uniform permutation. `theta = inf` is the true ranking.
- Stored rankings are position arrays. `pos[t, i]` is the rank of candidate `i` in trial `t`. Rank 0 is first. `np.argsort(pos, axis=1)` lists candidates in ranked order.
- Firm `j` scores candidate `i` by `S_j(i) = lam_j * public_rank[i] + (1 - lam_j) * private_rank[i]`. Lower is better. **`lam` is the weight on the public ranking.** `lam = 1` is all public. `lam = 0` is all private.
- The distinct behaviors of that score are finite. Breakpoints are `x / (x + y)` for ranks `x, y` in `1 .. n-1`. Actions are `0`, `1`, one midpoint per open interval, and each breakpoint (`src/monoculture/game.py`).
- Ties are broken by a fresh random permutation per firm per trial. On its turn a firm hires its best-scored remaining candidate. Pick order is one shuffle of `k` copies of each firm.
- `W` is total value hired. `efficiency = W / W_max`, where `W_max` is the value of hiring the true top `ell`. Recall is the share of that true top set that gets hired, `overlap / ell`.
- One `Market` draws rankings, tie-breaks, and the pick order once. Every weight profile is scored on those same draws.
- Nash means exact Nash. Only where none exists is an epsilon-Nash reported instead (no deviation gains more than one standard error), and the outputs say which.

## Experiments

exp0 replicates Kleinberg and Raghavan's binary game and adds blending to it. exp1 to exp4 study the blended game at larger sizes. Each run writes `results/<name>/config.json` next to its CSVs. Plot scripts only read those CSVs.

| | Question | Default run | Outputs |
|---|---|---|---|
| exp0 | K&R Figure 3, then the same game with blending. Where is all-public an equilibrium with lower welfare than an alternative, and does blending remove that? | `n=3`, uniform values, `theta` 0 to 4; `--game binary` (A or H) or `blend` (7 exact actions); exact (101x101) or `--method mc` (41x41, 20k trials) | `results/exp0/equilibria{_blend}{_mc}.csv`; figures `equilibrium_regions{_mc}.png`, `comparison{_vertical}{_mc}.png` |
| exp1 | Two firms. Does a blend beat both corners, and is the welfare-best blend a Nash equilibrium? | `n=10`, `k=1`, `theta_public=1`, `theta_private` from 0.5 to 1.0 by 0.01, 10k trials | `results/exp1/summary.csv`; figures `welfare.png`, `summary.png`, `heatmaps.png`. `grid.csv` is not in git (about 200 MB) and only the heatmaps need it. |
| exp2 | Many firms, one shared weight, hired fraction fixed at 20%. Is the welfare-best shared weight a symmetric Nash? | `m` in {1, 2, 3, 4, 6, 8}, `k=1`, `theta_public=1`, `theta_private=0.5`, 5k trials; `--fixed-n N` holds the pool at `N` instead | `results/exp2/{sweep,probes,summary}.csv`; figure `heatmaps.png` |
| exp3 | One firm has a much noisier private ranking. How much recall does it cost, with equal weights vs best responses? | `n=50`, `k=1`, `m` in {2, 3, 4, 6, 8}, `theta_public=1`, `theta_base=0.5`, `theta_noisy=0.05`, 5k trials | `results/exp3/{results,deltas,trace}.csv`; figure `harm.png` |
| exp4 | No hiring. Does blending two Mallows rankings reduce Kendall-tau distance to the truth? | `n=10`, `theta` from 0.1 to 2.0 by 0.1, 10k trials | `results/exp4/{grid,summary}.csv`; figures `blend.png`, `blend_best{_vertical}.png` |

exp3 compares equal weights with best-response dynamics on the exact actions. Each scheme is run twice on coupled markets: `with_p` (firm 0 keeps the noisy ranking) and `replaced` (firm 0's ranking is redrawn at `theta_base`). `delta_p = recall(replaced) - recall(with_p)`. Positive means the noisy firm lowered recall.

## Layout

```
src/monoculture/     Mallows sampler, values, hiring, exact lambda actions
experiments/         one script per experiment; writes results/<name>/*.csv
plotting/            reads those CSVs; writes results/<name>/figures/*.png
plotting/style.py    the shared look of every figure: fonts, colors, labels
tests/
```

## Run

From the repo root, with the venv Python so `monoculture` imports. With `make` (macOS, Linux):

```bash
make setup
make test
make exp0    # K&R Figure 3 and its blended version, exact and Monte Carlo
make exp1    # regenerates the two-firm grid, then the figures
make exp2
make exp3
make exp4
make plots   # redraws figures from the CSVs already in results/
```

Without `make` (Windows), run the same steps directly:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/python -m pytest -q
.venv/Scripts/python experiments/exp1.py
.venv/Scripts/python plotting/plot_exp1.py    # likewise exp2, exp3, exp4
```

The exp1 heatmaps are skipped when `results/exp1/grid.csv` is missing; every other figure is drawn from committed CSVs. Flags are argparse on each script. Lists are comma-separated, for example `--ms 2,4,8`. `--quick` writes to `results/<name>_quick/` and does not touch the saved runs.
