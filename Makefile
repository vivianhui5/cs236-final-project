PY := .venv/bin/python

.PHONY: setup test exp1 exp2 exp3 exp4 plots

setup:
	python3 -m venv .venv
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

exp1:
	$(PY) experiments/exp1_exact.py
	$(PY) plotting/plot_exp1_exact.py
	$(PY) plotting/plot_fig1_welfare.py

exp2:
	$(PY) experiments/exp2_exact.py --hire-fraction 0.2 --ms 1,2,3,4,6,8 --ks 1 --theta-private 0.5 --trials 5000
	$(PY) plotting/plot_exp2_recovery.py

exp3:
	$(PY) experiments/exp3_exact.py
	$(PY) plotting/plot_exp3.py
	$(PY) plotting/plot_exp3_harm.py

exp4:
	$(PY) experiments/exp4_blend_kendall.py
	$(PY) plotting/plot_exp4_blend_kendall.py

plots:
	$(PY) plotting/plot_exp2_recovery.py
	$(PY) plotting/plot_exp3.py
	$(PY) plotting/plot_exp3_harm.py
	$(PY) plotting/plot_exp4_blend_kendall.py
	@if [ -f results/exp1_exact/grid.csv ]; then \
		$(PY) plotting/plot_exp1_exact.py && $(PY) plotting/plot_fig1_welfare.py; \
	else \
		echo "skip exp1 figures: results/exp1_exact/grid.csv is not in the repo (make exp1 regenerates it)"; \
	fi
