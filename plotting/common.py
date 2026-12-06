import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from monoculture.io import REPO_ROOT, RESULTS_DIR

MINUS = "−"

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

# Serif, small type, vector-friendly: used by the figures that go in the paper.
PAPER_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
}


def paper_style(**overrides):
    plt.rcParams.update({**PAPER_STYLE, **overrides})


def fmt_theta(value) -> str:
    return f"{float(value):.4g}"


def choose_exp(default):
    return sys.argv[1] if len(sys.argv) > 1 else default


def load(exp: str, name: str) -> pd.DataFrame:
    path = RESULTS_DIR / exp / name
    if not path.exists():
        raise SystemExit(f"{path.relative_to(REPO_ROOT)} not found; run the matching experiment first")
    return pd.read_csv(path)


def save(fig, exp: str, name: str, formats=None) -> None:
    # `name` with an extension saves that file; without one, saves each of `formats`.
    out = RESULTS_DIR / exp / "figures"
    out.mkdir(parents=True, exist_ok=True)
    names = [name] if formats is None else [f"{name}.{ext}" for ext in formats]
    for n in names:
        fig.savefig(out / n)
        print(f"  wrote {(out / n).relative_to(REPO_ROOT)}")
    plt.close(fig)


def facet_grid(n_rows: int, n_cols: int, width: float = 4.0, height: float = 3.2, **kw):
    kw.setdefault("layout", "constrained")
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(width * n_cols, height * n_rows), squeeze=False, **kw)
    return fig, axes
