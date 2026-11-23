import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from monoculture.io import REPO_ROOT, RESULTS_DIR

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
})


def fmt_theta(value) -> str:
    return f"{float(value):.4g}"


def choose_exp(default):
    import sys
    return sys.argv[1] if len(sys.argv) > 1 else default


def load(exp: str, name: str) -> pd.DataFrame:
    path = RESULTS_DIR / exp / name
    if not path.exists():
        raise SystemExit(f"{path.relative_to(REPO_ROOT)} not found; run experiments/{exp}.py first")
    return pd.read_csv(path)


def save(fig, exp: str, name: str) -> None:
    path = RESULTS_DIR / exp / "figures" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path.relative_to(REPO_ROOT)}")


def facet_grid(n_rows: int, n_cols: int, width: float = 4.0, height: float = 3.2, **kw):
    kw.setdefault("layout", "constrained")
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(width * n_cols, height * n_rows), squeeze=False, **kw)
    return fig, axes
