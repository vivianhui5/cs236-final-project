# Blending public and private rankings

Code for our CS236 final project (Aarna Pal-Yadav and Vivian Hui).

We extend Kleinberg and Raghavan, *Algorithmic Monoculture and Social Welfare* (PNAS 2021).
In their model each firm hires using either a shared public ranking or its own private
ranking. Here each firm blends the two, scoring candidates by
`lam * public rank + (1 - lam) * private rank`, and chooses the weight `lam`.
The paper says "decision maker" where the code says "firm".

## Code

```
src/monoculture/   the model: Mallows rankings, the hiring market, exact solver for small games
experiments/       one script per experiment; writes CSVs to results/expN/
plotting/          one script per experiment; reads those CSVs, writes results/expN/figures/
tests/
```

- exp0: replicates K&R Figure 3, then the same game with blending
- exp1: two firms, every pair of weights
- exp2: many firms sharing one weight
- exp3: one firm with a much noisier private ranking
- exp4: blending two rankings, without hiring

## Running

Needs Python 3.10+.

```bash
make setup    # create .venv and install dependencies
make test
make exp1     # run exp1 and draw its figures (same for exp0, exp2, exp3, exp4)
make plots    # redraw every figure from the saved CSVs
```

Without make (e.g. on Windows):

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/python experiments/exp1.py
.venv/Scripts/python plotting/plot_exp1.py
```

Every script takes `--help`. `--quick` does a small test run into `results/expN_quick/`.
`results/exp1/grid.csv` is too large for GitHub, so the exp1 heatmaps need `make exp1` first.
