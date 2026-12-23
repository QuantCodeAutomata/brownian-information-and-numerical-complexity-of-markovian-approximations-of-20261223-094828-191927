"""Boundary-window phase transition of positive-part Euler (Theorem 2.3, Lemma 6.3, Corollary 6.5)."""

import math
import time
from functools import partial

import numpy as np

from src import config
from src.cir import simulate_frozen_memory
from src.kernel import Kernel
from src.reporting import (kernel_for, new_figure, parse_full_flag, save_figure, wilson_interval,
                           write_summary, write_table)
from src.schemes import euler_coefficients, simulate_paths
from src.transforms import exact_transform, window_probability


def step_count(mesh_exponent: float, c_n: float) -> int:
    """N = ceil(e^{B C_n})."""
    return int(math.ceil(math.exp(mesh_exponent * c_n)))


def exact_window(kernel: Kernel, width: float) -> float:
    """P(X_T^n <= width) from the Riccati transform (Theorem 6.4)."""
    transform = partial(exact_transform, kernel, horizon=config.HORIZON, b=config.B_DRIFT, x0=0.0,
                        lam=0.0, nu=config.NU)
    return window_probability(lambda q: transform(q, n_steps=config.RICCATI_STEPS), width)


def reference_rows(kernel: Kernel, n_paths: int) -> list[dict]:
    """Gold standards for p_theta: exact X^n and frozen-memory CIR with N = ceil(C_n^{2/alpha})."""
    width = math.exp(-config.E3_THETA * kernel.c_n)
    n_steps = min(config.boundary_step_count(2.0 / kernel.alpha, kernel.c_n), config.E3_CIR_MAX_STEPS)
    cir = simulate_frozen_memory(kernel, n_steps, config.HORIZON, config.B_DRIFT, 0.0, 0.0, config.NU,
                                 n_paths, config.SEED + 3, n_chunks=config.N_CHUNKS)["terminal"]
    hits = int(np.sum(cir <= width))
    low, high = wilson_interval(hits, n_paths)
    return [{"alpha": kernel.alpha, "C_n": kernel.c_n, "reference": "exact_transform", "N": "",
             "p_window": exact_window(kernel, width), "ci_low": "", "ci_high": ""},
            {"alpha": kernel.alpha, "C_n": kernel.c_n, "reference": "frozen_memory_cir", "N": n_steps,
             "p_window": hits / n_paths, "ci_low": low, "ci_high": high}]


def small_ball_rows(kernel: Kernel, mesh_exponent: float, n_steps: int, terminal: np.ndarray) -> list[dict]:
    """P(|Y_N| <= w) against h^P + w log C_n / (C_n h) for 0 < w <= b C_n h / 8 (Corollary 6.5)."""
    h = config.HORIZON / n_steps
    limit = config.B_DRIFT * kernel.c_n * h / 8.0
    widths = {f"limit*{f:g}": f * limit for f in config.E3_WIDTH_FRACTIONS}
    widths["exp(-theta C)"] = math.exp(-config.E3_THETA * kernel.c_n)
    widths["C^-2"] = kernel.c_n**-2.0
    rows = []
    for name, width in widths.items():
        if width > limit * (1 + 1e-12):
            continue
        prob = float(np.mean(np.abs(terminal) <= width))
        row = {"alpha": kernel.alpha, "C_n": kernel.c_n, "B": mesh_exponent, "N": n_steps, "width_rule": name,
               "w": width, "w_log_C_over_C_h": width * math.log(kernel.c_n) / (kernel.c_n * h),
               "p_window": prob}
        for p in config.E3_LEMMA_P:
            row[f"ratio_P{p:g}"] = prob / (h**p + row["w_log_C_over_C_h"])
        rows.append(row)
    return rows


def negative_excursion_rows(kernel: Kernel, mesh_exponent: float, n_steps: int, out: dict) -> list[dict]:
    """P(min Y < -R) and the memory bound on the good event (Lemma 6.3), R = K_P C^2 h log(1/h)."""
    h = config.HORIZON / n_steps
    rows = []
    for k_p in config.E3_LEMMA_K:
        radius = k_p * kernel.c_n**2 * h * math.log(1.0 / h)
        good = out["minimum"] >= -radius
        bound = radius * kernel.d_n / kernel.c_n
        row = {"alpha": kernel.alpha, "C_n": kernel.c_n, "B": mesh_exponent, "N": n_steps, "K_P": k_p, "R": radius,
               "p_min_below_minus_R": float(1.0 - good.mean()),
               "max_negative_memory_over_bound_on_good_event":
                   float(out["neg_memory"][good].max() / bound) if good.any() else float("nan")}
        for p in config.E3_LEMMA_P:
            row[f"h_pow_{p:g}"] = h**p
        rows.append(row)
    return rows


def phase_rows(n_paths: int, max_steps: int) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Window probabilities for every (alpha, C_n, B) plus the Lemma 6.3 / Corollary 6.5 diagnostics."""
    windows, references, small_ball, excursions = [], [], [], []
    for alpha in config.ALPHAS:
        for c_n in config.E3_C_VALUES:
            kernel = kernel_for(alpha, c_n)
            references += reference_rows(kernel, config.E3_CIR_PATHS)
            width = math.exp(-config.E3_THETA * c_n)
            for mesh_exponent in config.E3_B_VALUES:
                n_steps = step_count(mesh_exponent, c_n)
                if n_steps > max_steps:
                    continue
                start = time.time()
                coef = euler_coefficients(kernel, n_steps, config.HORIZON, config.B_DRIFT, 0.0, 0.0, config.NU)
                paths = n_paths if n_steps <= config.E3_LARGE_STEPS else max(n_paths // 4, 1)
                out = simulate_paths(coef, paths, config.SEED, positive=True, n_chunks=config.N_CHUNKS,
                                     memory_weight=kernel.omega / kernel.c_n)
                hits = int(np.sum(np.abs(out["terminal"]) <= width))
                low, high = wilson_interval(hits, paths)
                windows.append({"alpha": alpha, "C_n": c_n, "B": mesh_exponent, "N": n_steps, "paths": paths,
                                "w": width, "d_n_h": kernel.d_n * coef.h, "hits": hits,
                                "p_window": hits / paths, "ci_low": low, "ci_high": high,
                                "p_positive_part_window": float(np.mean(out["terminal"] <= width))})
                small_ball += small_ball_rows(kernel, mesh_exponent, n_steps, out["terminal"])
                excursions += negative_excursion_rows(kernel, mesh_exponent, n_steps, out)
                print(f"alpha={alpha} C={c_n} B={mesh_exponent} N={n_steps}: {time.time() - start:.1f}s",
                      flush=True)
    return windows, references, small_ball, excursions


def plot(windows: list[dict], references: list[dict]) -> None:
    """Window probability against C_n for every mesh exponent B."""
    fig, axes = new_figure(len(config.ALPHAS))
    for ax, alpha in zip(axes, config.ALPHAS):
        for mesh_exponent in config.E3_B_VALUES:
            sub = [r for r in windows if r["alpha"] == alpha and r["B"] == mesh_exponent]
            if sub:
                p = np.array([r["p_window"] for r in sub])
                ax.errorbar([r["C_n"] for r in sub], p,
                            yerr=[p - [r["ci_low"] for r in sub], [r["ci_high"] for r in sub] - p],
                            marker="o", ms=3, label=f"Euler, B={mesh_exponent}")
        exact = [r for r in references if r["alpha"] == alpha and r["reference"] == "exact_transform"]
        ax.plot([r["C_n"] for r in exact], [r["p_window"] for r in exact], "k--", label="exact X^n")
        ax.set(title=f"alpha={alpha}, theta={config.E3_THETA}", xlabel="C_n",
               ylabel="P(|Y_N| <= exp(-theta C_n))")
        ax.legend(fontsize=7)
    save_figure(fig, "exp3_window_probability")


def main() -> None:
    """Run the experiment and write its tables, figure and summary."""
    full = parse_full_flag(__doc__)
    n_paths = config.E3_PATHS_FULL if full else config.E3_PATHS_RUN
    max_steps = config.E3_MAX_STEPS_FULL if full else config.E3_MAX_STEPS_RUN
    start = time.time()
    windows, references, small_ball, excursions = phase_rows(n_paths, max_steps)
    write_table("exp3_window", windows)
    write_table("exp3_reference", references)
    write_table("exp3_small_ball", small_ball)
    write_table("exp3_negative_excursions", excursions)
    plot(windows, references)
    write_summary("exp3_summary", {"paths": n_paths, "max_steps": max_steps, "theta": config.E3_THETA,
                                   "full": full, "runtime_seconds": time.time() - start})


if __name__ == "__main__":
    main()
