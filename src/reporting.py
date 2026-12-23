"""Aggregate tables, static figures and small statistics shared by the experiments."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

from src.kernel import Kernel, admissibility_report, build_kernel
from src import config

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be selected first)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def parse_full_flag(description: str) -> bool:
    """True when the experiment is run with ``--full``."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--full", action="store_true", help="run the large configuration of src/config.py")
    return parser.parse_args().full


def kernel_for(alpha: float, c_n: float) -> Kernel:
    """Kernel of the configured quadrature, checked against the finite-n parts of (1)."""
    kernel = build_kernel(alpha, c_n, config.KERNEL_DELTA, config.KERNEL_LAMBDA_MIN)
    report = admissibility_report(kernel, config.HORIZON)
    if report["max_k_over_limit"] > 1.0 + 1e-9:
        raise RuntimeError(f"k_n exceeds t^-alpha for alpha={alpha}, C_n={c_n}")
    return kernel


def write_table(name: str, rows: list[dict]) -> Path:
    """Write aggregate metrics (one row per parameter setting) to results/<name>.csv."""
    if not rows:
        raise ValueError(f"{name}: empty table")
    fields: list[str] = []
    for row in rows:
        fields.extend(k for k in row if k not in fields)
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6g}" if isinstance(v, (float, np.floating)) else v for k, v in row.items()})
    print(f"wrote {path.name}: {len(rows)} rows", flush=True)
    return path


def write_summary(name: str, summary: dict) -> Path:
    """Write the headline metrics of an experiment to results/<name>.json."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(json.dumps(summary, indent=2, default=float), flush=True)
    return path


def new_figure(n_panels: int, width: float = 5.0, height: float = 4.0) -> tuple:
    """Figure with ``n_panels`` side-by-side axes."""
    fig, axes = plt.subplots(1, n_panels, figsize=(width * n_panels, height), squeeze=False)
    return fig, list(axes[0])


def save_figure(fig, name: str) -> Path:
    """Save a static PNG into results/."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def fit_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope of log y on log x over the points with y > 0."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = (x > 0) & (y > 0)
    if keep.sum() < 2:
        return float("nan")
    return float(np.polyfit(np.log(x[keep]), np.log(y[keep]), 1)[0])


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval of a binomial proportion."""
    if trials < 1 or not 0 <= successes <= trials:
        raise ValueError("invalid binomial counts")
    p = successes / trials
    denom = 1.0 + z**2 / trials
    centre = (p + z**2 / (2 * trials)) / denom
    half = z * np.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denom
    return float(max(centre - half, 0.0)), float(min(centre + half, 1.0))
