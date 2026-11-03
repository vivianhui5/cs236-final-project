import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from monoculture import io
from monoculture.values import expected_order_statistics

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "exp2_many_dms.py"


def run_experiment(monkeypatch, tmp_path, *args):
    monkeypatch.setattr(io, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(io, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--trials", "20", "--lam-step", "0.5",
                                      "--theta-private", "0.25", *args])
    runpy.run_path(str(SCRIPT), run_name="__main__")


def test_fraction_pools_and_public_baseline(monkeypatch, tmp_path):
    run_experiment(monkeypatch, tmp_path, "--hire-fractions", "0.1,0.2,0.5",
                   "--ms", "1,2", "--ks", "1,3")
    output = tmp_path / "results" / "exp2_fixed_fraction"
    sweep = pd.read_csv(output / "sweep.csv")
    summary = pd.read_csv(output / "summary.csv")
    assert len(summary) == 12
    assert len(sweep) == 36
    assert np.allclose(sweep.m * sweep.k / sweep.n, sweep.hire_fraction)
    public = sweep[sweep.lam == 1]
    assert np.allclose(public.jaccard, public.jaccard_public_topk)
    assert not (tmp_path / "results" / "exp2_many_dms").exists()


def test_noninteger_pool_rejected(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="noninteger pool"):
        run_experiment(monkeypatch, tmp_path, "--hire-fractions", "0.3",
                       "--ms", "1", "--ks", "1")
    assert not (tmp_path / "results").exists()


def test_original_fixed_pool_mode(monkeypatch, tmp_path):
    run_experiment(monkeypatch, tmp_path, "--n", "10", "--ms", "2", "--ks", "1")
    sweep = pd.read_csv(tmp_path / "results" / "exp2_many_dms" / "sweep.csv")
    assert len(sweep) == 3
    assert "hire_fraction" not in sweep.columns
    top2 = expected_order_statistics("gaussian", 10)[:2].sum()
    assert np.allclose(sweep.W / sweep.efficiency, top2)
