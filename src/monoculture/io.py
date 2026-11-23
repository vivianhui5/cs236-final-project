import json
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"


def experiment_name(base, ranking):
    # Mallows keeps the historical directory. Other rankings get a suffix.
    if ranking == "mallows":
        return base
    if ranking != "rum":
        raise ValueError(f"ranking must be mallows or rum, got {ranking!r}")
    return f"{base}_{ranking}"


def results_dir(name):
    path = RESULTS_DIR / name
    (path / "figures").mkdir(parents=True, exist_ok=True)
    return path


def save_config(out, args):
    config = dict(vars(args))
    config["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str))


def save_csv(df, path):
    df.to_csv(path, index=False)
    print(f"  wrote {path.relative_to(REPO_ROOT)} ({len(df)} rows)")


def floats(text):
    return [float(x) for x in text.split(",") if x.strip()]


def ints(text):
    return [int(x) for x in text.split(",") if x.strip()]


def strs(text):
    return [x.strip() for x in text.split(",") if x.strip()]
