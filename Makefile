# The venv's Python lives in a different place on Windows.
ifeq ($(OS),Windows_NT)
SYS_PY := python
PY := .venv/Scripts/python.exe
else
SYS_PY := python3
PY := .venv/bin/python
endif

.PHONY: setup test exp0 exp1 exp2 exp3 exp4 plots

setup:
	$(SYS_PY) -m venv .venv
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

exp0:
	$(PY) experiments/exp0.py
	$(PY) experiments/exp0.py --method mc
	$(PY) experiments/exp0.py --game blend
	$(PY) experiments/exp0.py --game blend --method mc
	$(PY) plotting/plot_exp0.py

exp1:
	$(PY) experiments/exp1.py
	$(PY) plotting/plot_exp1.py

exp2:
	$(PY) experiments/exp2.py
	$(PY) plotting/plot_exp2.py

exp3:
	$(PY) experiments/exp3.py
	$(PY) plotting/plot_exp3.py

exp4:
	$(PY) experiments/exp4.py
	$(PY) plotting/plot_exp4.py

plots:
	$(PY) plotting/plot_exp0.py
	$(PY) plotting/plot_exp1.py
	$(PY) plotting/plot_exp2.py
	$(PY) plotting/plot_exp3.py
	$(PY) plotting/plot_exp4.py
