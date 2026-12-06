# Blending Public and Private Rankings

CS236 final project, Aarna Pal-Yadav and Vivian Hui. This repo has simulations that extend Kleinberg & Raghavan, *Algorithmic Monoculture and Social Welfare* (PNAS 2021). In K&R each firm either follows a shared algorithm or uses its own noisier ranking. Here each firm blends the two instead.

## Model

- `n` candidates, where index 0 is the best. `m` firms each hire `k`, so `ell = m*k` candidates are hired in total. Skills are standard normal by default.
- Each ranking is a Mallows draw around the true order with accuracy `theta` (as in K&R; larger is more accurate). `--ranking rum` uses a Gaussian random utility model instead and writes to `results/<name>_rum/`.
- Firm `j` scores candidates by `S = lam_j * public_rank + (1 - lam_j) * private_rank`, where lower is better. `lam = 1` means all public and `lam = 0` means all private.
- Firms pick in a random order made of `k` turns per firm, and ties are broken at random.
- Outcomes are welfare `W` (total value hired) and the Jaccard overlap between the hired set and the true top `ell`.
- Each `Market` draws its rankings once, so every `lam` profile is scored on the same draws.

## Layout

```
src/monoculture/   library: Mallows and RUM samplers, Market, best response, exact n=3 solver
experiments/       one script per experiment; each writes CSVs and config.json to results/<name>/
plotting/          reads those CSVs and writes results/<name>/figures/
tests/             pytest
docs/              proposal, K&R paper, methodology and figure captions
```

| Experiment | Script | Paper figure |
|---|---|---|
| exp0: replicate K&R Fig. 3 (A vs H, exact) | `exp0_replicate_kr.py` | `exp0_replicate_kr/figures/equilibrium_regions.png` |
| exp1: two firms, full `(lam1, lam2)` grid | `exp1_two_dms.py`, `exp1_video.py` | `exp1_video_shared_precise/figures/fig1_welfare.pdf` |
| exp2: `m` firms, one shared `lam` | `exp2_many_dms.py` | `exp2_fixed_fraction/figures/recovery_heatmaps.pdf` |
| exp3: one inaccurate firm | `exp3_heterogeneous.py` | `exp3_heterogeneous/figures/harm_main.pdf` |
| exp4: Kendall tau of a blend of two rankings | `exp4_blend_kendall.py` | `exp4_blend_kendall/figures/improvement.png` |

## Running

```bash
make setup     # create .venv and install the package
make test
make exp0      # ~1 s
make exp1      # ~1 min
make exp2-fractions
make exp3      # ~1 min
make exp4      # ~15 min
make fig1      # paper Figure 1, several hours
make rum       # rerun exp0–4 with the Gaussian RUM
make plots     # redraw all figures from the saved CSVs
```

Pass `--help` to any experiment script to see its flags. `make quick` runs small versions of exp0–3 and overwrites their results.
