"""Local CIR/squared-Bessel information estimates (Lemmas 3.1, 3.2, A.1, A.2, Theorem A.3)."""

import math
import time

import numpy as np

from src import config
from src.local_cir import (grid_information, hitting_time_check, initial_separation, subsolution_values,
                           survival_analytic, survival_monte_carlo, trial_statistics)
from src.reporting import fit_slope, new_figure, parse_full_flag, save_figure, write_summary, write_table


def survival_rows(n_paths: int) -> list[dict]:
    """P(inf_{[s,1]} Z > 0) against I_{s/t}(1-delta/2, delta/2) and the order delta (s/t)^{1-delta/2}."""
    rows = []
    for delta in config.E8_DELTAS:
        for kappa in config.E8_KAPPAS:
            for ratio in config.E8_ST_RATIOS:
                substeps = config.E8_SURVIVAL_SUBSTEPS if kappa == 0 else config.E8_SURVIVAL_SUBSTEPS[1:2]
                analytic = survival_analytic(delta, kappa, ratio, 1.0)
                for n_sub in substeps:
                    estimate = survival_monte_carlo(delta, kappa, ratio, 1.0, n_paths, n_sub,
                                                    config.E8_ZERO_TOL, config.SEED + 81)
                    rows.append({"delta": delta, "kappa": kappa, "s_over_t": ratio, "substeps": n_sub,
                                 "analytic": analytic, "mc_bridge": estimate["bridge"],
                                 "mc_bridge_se": estimate["bridge_se"],
                                 "z_score": (estimate["bridge"] - analytic) / estimate["bridge_se"],
                                 "mc_tolerance": estimate["tolerance"],
                                 "analytic_over_order": analytic / (delta * ratio ** (1 - delta / 2))})
        print(f"survival delta={delta} done", flush=True)
    return rows


def hitting_rows(n_paths: int) -> list[dict]:
    """P(T_0 > 1 | Z_0 = z) against the law z / (2 G_{1-delta/2})."""
    rows = []
    for delta in config.E8_DELTAS:
        for z0 in config.E8_HITTING_STARTS:
            estimate, error, analytic = hitting_time_check(z0, delta, 1.0, n_paths,
                                                           config.E8_SURVIVAL_SUBSTEPS[0], config.SEED + 82)
            rows.append({"delta": delta, "z0": z0, "mc": estimate, "mc_se": error, "analytic": analytic,
                         "z_score": (estimate - analytic) / error})
    return rows


def separation_rows(n_pairs: int) -> list[dict]:
    """E |Z1 - Z2| / delta for the coupling of Lemma 3.1."""
    rows = []
    for delta in config.E8_DELTAS:
        for kappa in config.E8_KAPPAS:
            for a0 in config.E8_A0_VALUES:
                value, error = initial_separation(delta, kappa, a0, config.E8_SEPARATION_STEPS, n_pairs,
                                                  config.SEED + 83)
                rows.append({"delta": delta, "kappa": kappa, "a0": a0, "mean_abs_difference": value,
                             "se": error, "over_delta": value / delta})
    return rows


def trial_rows(n_pairs: int) -> list[dict]:
    """Both bounds of eq (52) for the first regeneration trial (r = 0), h = 1/M."""
    rows = []
    for delta in config.E8_DELTAS:
        for kappa in config.E8_GRID_KAPPAS:
            for h in config.E8_TRIAL_WIDTHS:
                difference, survival = trial_statistics(delta, kappa, h, config.E8_TRIAL_SUBSTEPS, n_pairs,
                                                        config.SEED + 84)
                rows.append({"delta": delta, "kappa": kappa, "h": h, "mean_abs_difference": difference,
                             "difference_over_delta_h": difference / (delta * h), "p_S": survival,
                             "p_S_over_delta_h_power": survival / (delta * h ** (1 - delta / 2))})
    return rows


def immigration(delta: float, shape: str, n_cells: int) -> np.ndarray:
    """a(t) on the fine mesh: constant delta, or a sinusoid with values in [(1-eps) delta, delta]."""
    times = np.arange(n_cells) / n_cells
    if shape == "constant":
        return np.full(n_cells, delta)
    return delta * (1.0 - config.E8_EPSILON * 0.5 * (1.0 + np.sin(2 * math.pi * times)))


def grid_rows(n_pairs: int, n_cells: int) -> tuple[list[dict], list[dict]]:
    """Coupling lower bound of inf E|Z_1 - D| and E Var(sqrt Z_1 | G_M) with their log-M slopes."""
    cells = [2**k for k in config.E8_GRID_LOG2]
    half = len(cells) // 2
    rows, slopes = [], []
    for delta in config.E8_DELTAS:
        cases = [(kappa, "constant") for kappa in config.E8_GRID_KAPPAS] + [(0.0, "sinusoidal")]
        for kappa, shape in cases:
            start = time.time()
            out = grid_information(immigration(delta, shape, n_cells), kappa, cells, n_pairs, config.SEED + 85)
            for i, m in enumerate(cells):
                scale = delta * m ** (-delta / 2)
                rows.append({"delta": delta, "kappa": kappa, "immigration": shape, "M": m,
                             "l1": out["l1"][i], "l1_se": out["l1_se"][i],
                             "l1_over_delta_M_power": out["l1"][i] / scale,
                             "sqrt_variance": out["sqrt_variance"][i],
                             "sqrt_variance_se": out["sqrt_variance_se"][i],
                             "sqrt_variance_over_delta_M_power": out["sqrt_variance"][i] / scale})
            slopes.append({"delta": delta, "kappa": kappa, "immigration": shape, "predicted_slope": -delta / 2,
                           "slope_l1": fit_slope(cells, out["l1"]),
                           "slope_l1_coarse": fit_slope(cells[:half + 1], out["l1"][:half + 1]),
                           "slope_l1_fine": fit_slope(cells[half:], out["l1"][half:]),
                           "slope_sqrt_variance": fit_slope(cells, out["sqrt_variance"]),
                           "slope_sqrt_variance_coarse": fit_slope(cells[:half + 1], out["sqrt_variance"][:half + 1]),
                           "slope_sqrt_variance_fine": fit_slope(cells[half:], out["sqrt_variance"][half:])})
            print(f"grid delta={delta} kappa={kappa} {shape}: {time.time() - start:.1f}s", flush=True)
    return rows, slopes


def subsolution_rows() -> list[dict]:
    """Pointwise check of eq (53) on a grid of pairs 0 <= y <= x."""
    x = np.logspace(-8, 3, 221)[:, None]
    ratio = np.concatenate(([0.0], np.logspace(-10, 0, 200), 1 - np.logspace(-10, -0.5, 100)))
    y = x * ratio
    rows = []
    for delta in config.E8_DELTAS:
        p = 1.0 + config.E8_VARTHETA * delta
        lower, values, upper = subsolution_values(np.broadcast_to(x, y.shape), y, p, config.E8_E_PARAM)
        slack = 1e-12
        rows.append({"delta": delta, "p": p, "e": config.E8_E_PARAM, "pairs": y.size,
                     "lower_violations": int(np.sum(lower > values * (1 + slack))),
                     "upper_violations": int(np.sum(values > upper * (1 + slack))),
                     "max_lower_over_F": float(np.max(lower[values > 0] / values[values > 0])),
                     "max_F_over_upper": float(np.max(values[upper > 0] / upper[upper > 0]))})
    return rows


def plot(survival: list[dict], grids: list[dict]) -> None:
    """Survival probabilities and grid-coupling decay."""
    fig, axes = new_figure(3, 5.0)
    for delta in config.E8_DELTAS:
        sub = [r for r in survival if r["delta"] == delta and r["kappa"] == 0
               and r["substeps"] == config.E8_SURVIVAL_SUBSTEPS[1]]
        line, = axes[0].loglog([r["s_over_t"] for r in sub], [r["analytic"] for r in sub], label=f"delta={delta}")
        axes[0].loglog([r["s_over_t"] for r in sub], [r["mc_bridge"] for r in sub], "o", color=line.get_color())
        sub = [r for r in grids if r["delta"] == delta and r["kappa"] == 0 and r["immigration"] == "constant"]
        axes[1].loglog([r["M"] for r in sub], [r["l1"] / delta for r in sub], "o-", label=f"delta={delta}")
        axes[2].loglog([r["M"] for r in sub], [r["sqrt_variance"] / delta for r in sub], "o-",
                       label=f"delta={delta}")
    axes[0].set(title="Survival (lines analytic, dots MC)", xlabel="s/t", ylabel="P(inf Z > 0)")
    axes[1].set(title="L1 coupling statistic / delta", xlabel="M", ylabel="E|Z1-Z2|/(2 delta)")
    axes[2].set(title="Conditional variance of sqrt(Z_1) / delta", xlabel="M", ylabel="E Var / delta")
    for ax in axes:
        ax.legend(fontsize=8)
    save_figure(fig, "exp8_local_cir")


def main() -> None:
    """Run the experiment and write its tables, figure and summary."""
    full = parse_full_flag(__doc__)
    survival_paths = config.E8_SURVIVAL_PATHS_FULL if full else config.E8_SURVIVAL_PATHS_RUN
    grid_paths = config.E8_GRID_PATHS_FULL if full else config.E8_GRID_PATHS_RUN
    fine_cells = config.E8_FINE_CELLS_FULL if full else config.E8_FINE_CELLS_RUN
    start = time.time()
    write_table("exp8_subsolution", subsolution_rows())
    survival = survival_rows(survival_paths)
    write_table("exp8_survival", survival)
    write_table("exp8_hitting_time", hitting_rows(survival_paths))
    write_table("exp8_separation", separation_rows(config.E8_SEPARATION_PATHS))
    write_table("exp8_regeneration_trial", trial_rows(config.E8_SEPARATION_PATHS))
    grids, slopes = grid_rows(grid_paths, fine_cells)
    write_table("exp8_grid", grids)
    write_table("exp8_grid_slopes", slopes)
    plot(survival, grids)
    write_summary("exp8_summary", {"full": full, "survival_paths": survival_paths, "grid_paths": grid_paths,
                                   "fine_cells": fine_cells, "runtime_seconds": time.time() - start})


if __name__ == "__main__":
    main()
