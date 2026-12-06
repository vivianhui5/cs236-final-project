PY := .venv/bin/python

.PHONY: setup test exp0 exp1 exp1-video exp2 exp2-fractions exp3 exp4 fig1 rum all plots quick

setup:
	python3 -m venv .venv
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

exp0:
	$(PY) experiments/exp0_replicate_kr.py && $(PY) plotting/plot_exp0.py

exp1:
	$(PY) experiments/exp1_two_dms.py && $(PY) plotting/plot_exp1.py

exp1-video:
	$(PY) experiments/exp1_video.py && $(PY) plotting/plot_exp1_video.py

exp2:
	$(PY) experiments/exp2_many_dms.py && $(PY) plotting/plot_exp2.py

exp2-fractions:
	$(PY) experiments/exp2_many_dms.py --hire-fractions 0.1,0.2,0.5 --ms 1,2,3,4,6,8
	$(PY) plotting/plot_exp2_fixed_fraction.py && $(PY) plotting/plot_exp2_recovery.py

exp3:
	$(PY) experiments/exp3_heterogeneous.py && $(PY) plotting/plot_exp3.py && $(PY) plotting/plot_exp3_harm.py

exp4:
	$(PY) experiments/exp4_blend_kendall.py && $(PY) plotting/plot_exp4_blend_kendall.py

# Paper Figure 1. 100k trials on a 0.01 lambda grid: several hours. Resumes from parts/.
fig1:
	$(PY) experiments/exp1_video.py --shared --name exp1_video_shared_precise \
		--theta-start 0.1 --theta-end 0.955 --theta-step 0.045 \
		--lam-step 0.01 --lam-min 0.3 --trials 100000 --workers 1 --cache-mb 256
	$(PY) plotting/plot_fig1_welfare.py exp1_video_shared_precise

rum:
	$(PY) experiments/exp0_replicate_kr.py --ranking rum && $(PY) plotting/plot_exp0.py exp0_replicate_kr_rum
	$(PY) experiments/exp1_two_dms.py --ranking rum && $(PY) plotting/plot_exp1.py exp1_two_dms_rum
	$(PY) experiments/exp1_video.py --ranking rum && $(PY) plotting/plot_exp1_video.py exp1_video_rum
	$(PY) experiments/exp2_many_dms.py --ranking rum && $(PY) plotting/plot_exp2.py exp2_many_dms_rum
	$(PY) experiments/exp3_heterogeneous.py --ranking rum && $(PY) plotting/plot_exp3.py exp3_heterogeneous_rum
	$(PY) experiments/exp4_blend_kendall.py --ranking rum && $(PY) plotting/plot_exp4_blend_kendall.py exp4_blend_kendall_rum

all: exp0 exp1 exp2 exp3

# Redraw every figure from the saved CSVs.
plots:
	for i in 0 1 2 3; do $(PY) plotting/plot_exp$$i.py || exit 1; done
	$(PY) plotting/plot_exp1_video.py
	$(PY) plotting/plot_exp1_video.py exp1_video_shared
	$(PY) plotting/plot_exp2_fixed_fraction.py
	$(PY) plotting/plot_exp2_recovery.py
	$(PY) plotting/plot_exp3_harm.py
	$(PY) plotting/plot_exp4_blend_kendall.py
	$(PY) plotting/plot_fig1_welfare.py exp1_video_shared_precise

# Tiny runs of exp0-3. Overwrites their CSVs.
quick:
	for e in exp0_replicate_kr exp1_two_dms exp2_many_dms exp3_heterogeneous; do \
		$(PY) experiments/$$e.py --quick || exit 1; done
	for i in 0 1 2 3; do $(PY) plotting/plot_exp$$i.py || exit 1; done
