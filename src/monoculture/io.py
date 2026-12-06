import json
import os
import pickle
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"

# Flags that change how a run is executed, not what it computes.
RUN_ONLY = {"workers", "chunks_per_worker", "cache_mb", "fresh"}


def results_dir(name):
    path = RESULTS_DIR / name
    (path / "figures").mkdir(parents=True, exist_ok=True)
    return path


def save_config(out, args, name="config.json"):
    config = dict(vars(args))
    config["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / name).write_text(json.dumps(config, indent=2, default=str))


def checkpoint_dir(out, args, name="parts"):
    # Saved partial results are reused only if they came from the same settings.
    path = out / name
    path.mkdir(exist_ok=True)
    settings = json.dumps({k: v for k, v in vars(args).items() if k not in RUN_ONLY},
                          sort_keys=True, default=str)
    stamp = path / "settings.json"
    if getattr(args, "fresh", False) or not stamp.exists() or stamp.read_text() != settings:
        for f in [*path.glob("*.pkl"), *path.glob("*.tmp")]:
            f.unlink()
        stamp.write_text(settings)
    return path


def save_pickle(obj, path):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_csv(df, path):
    df.to_csv(path, index=False)
    print(f"  wrote {path.relative_to(REPO_ROOT)} ({len(df)} rows)")


def floats(text):
    return [float(x) for x in text.split(",") if x.strip()]


def ints(text):
    return [int(x) for x in text.split(",") if x.strip()]
