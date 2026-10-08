"""Helpers for experiment scripts: output folders, configs, CSVs."""

import json
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"


def results_dir(name: str) -> Path:
    path = RESULTS_DIR / name
    (path / "figures").mkdir(parents=True, exist_ok=True)
    return path


def save_config(out: Path, args) -> None:
    config = dict(vars(args)) if not isinstance(args, dict) else dict(args)
    config["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str))


def save_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)
    print(f"  wrote {path.relative_to(REPO_ROOT)} ({len(df)} rows)")


def floats(text: str) -> list[float]:
    """Parse a comma-separated CLI list of floats."""
    return [float(x) for x in text.split(",") if x.strip()]


def ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def strs(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()]
