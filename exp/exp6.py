"""Multilevel level variances and work bounds of dyadic Euler hierarchies (Section 7).

Corollary 2.4 (no uniform power rate), Theorem 7.2 (conditional variance on
exponential grids), Corollary 7.3 (level-variance bounds) and the work
inequality (51), for both diffusion coefficients of scheme (31).
"""

import math
import time

import numpy as np

from src import config
from src.coupling import bridge_conditional_error, coupled_hierarchy
from src.kernel import Kernel
from src.reporting import fit_slope, kernel_for, new_figure, parse_full_flag, save_figure, write_summary, write_table
from src.schemes import euler_coefficients

SCHEMES = (("signed", False), ("positive", True))


def window_levels(c_n: float, a: float, b: float) -> tuple[int, int]:
    """(l_A, l_B) = (floor(A C_n / log 2), floor(B C_n / log 2)) of Corollary 7.3."""
    return math.floor(a * c_n / math.log(2.0)), math.floor(b * c_n / math.log(2.0))


def max_level(c_n: float) -> int:
    """Finest level of the hierarchy: the largest l_B plus the configured extra levels."""
    return max(window_levels(c_n, a, b)[1] for a, b in config.E6_A_B) + config.E6_EXTRA_LEVELS


def coefficients(kernel: Kernel, n_steps: int):
    """Scheme (31) of the basic model on ``n_steps`` cells."""
    return euler_coefficients(kernel, n_steps, config.HORIZON, config.B_DRIFT, 0.0, 0.0, config.NU)


def level_variances(kernel: Kernel, positive: bool, n_paths: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """v_l = Var(Y_l - Y_{l-1}), l = 1..L, their standard errors and E|Y_L - Y_l|^2, l = 0..L."""
    top = max_level(kernel.c_n)
    coefs = [coefficients(kernel, 2**level) for level in range(top, -1, -1)]
    terminal = coupled_hierarchy(coefs, [positive] * len(coefs), n_paths, config.SEED + 61,
                                 n_chunks=config.N_CHUNKS)["terminal"][:, ::-1]
    difference = np.diff(terminal, axis=1)
    centred = difference - difference.mean(axis=0)
    variance = (centred**2).sum(axis=0) / (n_paths - 1)
    fourth = (centred**4).mean(axis=0)
    se = np.sqrt(np.maximum(fourth - variance**2, 0.0) / n_paths)
    error_to_finest = ((terminal - terminal[:, -1:]) ** 2).mean(axis=0)
    return variance, se, error_to_finest


def level_rows(full: bool) -> list[dict]:
    """One row per (alpha, C_n, scheme, level)."""
    n_paths = config.E6_PATHS_FULL if full else config.E6_PATHS_RUN
    rows = []
    for alpha in config.ALPHAS:
        for c_n in config.E6_C_VALUES:
            start = time.time()
            kernel = kernel_for(alpha, c_n)
            for scheme, positive in SCHEMES:
                variance, se, error = level_variances(kernel, positive, n_paths)
                for level, (v, v_se) in enumerate(zip(variance, se), start=1):
                    rows.append({"alpha": alpha, "C_n": c_n, "scheme": scheme, "level": level,
                                 "h": config.HORIZON * 2.0**-level, "v_l": v, "v_l_se": v_se,
                                 "mse_to_finest": error[level]})
            print(f"levels alpha={alpha} C={c_n}: {time.time() - start:.1f}s", flush=True)
    return rows


def power_law_rows(levels: list[dict]) -> list[dict]:
    """sup over h_l <= C_n^{-P0} of v_l / (C_n^a h_l^beta) for the candidate laws of eq (9)."""
    rows = []
    keys = sorted({(r["alpha"], r["scheme"], r["C_n"]) for r in levels})
    for a, beta in config.E6_POWER_LAWS:
        for p0 in config.E6_P0_VALUES:
            for alpha, scheme, c_n in keys:
                part = [r for r in levels if (r["alpha"], r["scheme"], r["C_n"]) == (alpha, scheme, c_n)
                        and r["h"] <= c_n**-p0]
                constants = [r["v_l"] / (c_n**a * r["h"] ** beta) for r in part]
                rows.append({"alpha": alpha, "scheme": scheme, "a": a, "beta": beta, "P0": p0, "C_n": c_n,
                             "sup_normalised": max(constants), "levels_used": len(part)})
    return rows


def rate_rows(levels: list[dict]) -> list[dict]:
    """Fitted decay exponent of v_l in h_l on levels h_l <= 1/C_n^2, against xi/(1+xi) of Theorem 5.3."""
    rows = []
    for alpha, scheme, c_n in sorted({(r["alpha"], r["scheme"], r["C_n"]) for r in levels}):
        part = [r for r in levels if (r["alpha"], r["scheme"], r["C_n"]) == (alpha, scheme, c_n)
                and r["h"] <= c_n**-2.0]
        xi = 2.0 * config.B_DRIFT / (config.NU**2 * c_n)
        rows.append({"alpha": alpha, "scheme": scheme, "C_n": c_n,
                     "slope_v_l": fit_slope([r["h"] for r in part], [r["v_l"] for r in part]),
                     "rate_theorem_5_3": xi / (1.0 + xi), "levels_used": len(part)})
    return rows


def window_rows(levels: list[dict]) -> list[dict]:
    """Corollary 7.3 quantities and the work bound (51) on the window (l_A, l_B]."""
    rows = []
    for alpha, scheme, c_n in sorted({(r["alpha"], r["scheme"], r["C_n"]) for r in levels}):
        variance = {r["level"]: r["v_l"] for r in levels
                    if (r["alpha"], r["scheme"], r["C_n"]) == (alpha, scheme, c_n)}
        for a, b in config.E6_A_B:
            l_a, l_b = window_levels(c_n, a, b)
            window = range(l_a + 1, l_b + 1)
            total_sqrt = sum(math.sqrt(variance[l]) for l in window)
            cost_sum = sum(math.sqrt(2.0**l * variance[l]) for l in window)
            row = {"alpha": alpha, "scheme": scheme, "C_n": c_n, "A": a, "B": b, "l_A": l_a, "l_B": l_b,
                   "sum_sqrt_v": total_sqrt, "max_v": max(variance[l] for l in window),
                   "C2_max_v": c_n**2 * max(variance[l] for l in window),
                   "work_over_eps2_eAC": cost_sum**2 / math.exp(a * c_n)}
            for eps in config.E6_EPS_VALUES:
                row[f"work_eps={eps:g}"] = cost_sum**2 / eps**2
            rows.append(row)
    return rows


def conditional_rows(full: bool) -> list[dict]:
    """E Var(Y_T^{h_B} | G_A) of Theorem 7.2 and E_n(2^l) on the finest window mesh."""
    n_pairs = config.E6_BRIDGE_PAIRS_FULL if full else config.E6_BRIDGE_PAIRS_RUN
    rows = []
    for alpha in config.ALPHAS:
        for c_n in config.E6_C_VALUES:
            start = time.time()
            kernel = kernel_for(alpha, c_n)
            for a, b in config.E6_A_B:
                l_a, l_b = window_levels(c_n, a, b)
                coef = coefficients(kernel, 2**l_b)
                for scheme, positive in SCHEMES:
                    out = bridge_conditional_error(coef, [2**l_a], n_pairs, config.SEED + 62, positive,
                                                   n_chunks=config.N_CHUNKS)
                    rows.append({"alpha": alpha, "scheme": scheme, "C_n": c_n, "A": a, "B": b, "l_A": l_a,
                                 "l_B": l_b, "E_Var_fine_given_coarse": out["terminal"][0],
                                 "se": out["terminal_se"][0]})
            print(f"conditional alpha={alpha} C={c_n}: {time.time() - start:.1f}s", flush=True)
    return rows


def check_telescoping(levels: list[dict], windows: list[dict], conditional: list[dict]) -> list[dict]:
    """Inequality (50) with the finest window mesh as the proxy: sum sqrt(v_l) >= sqrt(E Var)."""
    rows = []
    for w in windows:
        match = next(r for r in conditional if all(r[k] == w[k] for k in ("alpha", "scheme", "C_n", "A", "B")))
        rows.append({k: w[k] for k in ("alpha", "scheme", "C_n", "A", "B")}
                    | {"sum_sqrt_v": w["sum_sqrt_v"], "sqrt_E_Var": math.sqrt(match["E_Var_fine_given_coarse"]),
                       "holds": w["sum_sqrt_v"] >= math.sqrt(match["E_Var_fine_given_coarse"]) * (1 - 0.05)})
    return rows


def plot(levels: list[dict], windows: list[dict], conditional: list[dict]) -> None:
    """Level variances against h_l and window quantities against C_n."""
    fig, axes = new_figure(len(config.ALPHAS) + 2)
    for ax, alpha in zip(axes, config.ALPHAS):
        for c_n in config.E6_C_VALUES:
            part = [r for r in levels if r["alpha"] == alpha and r["C_n"] == c_n and r["scheme"] == "positive"]
            ax.loglog([r["h"] for r in part], [r["v_l"] for r in part], marker="o", label=f"C_n={c_n:g}")
        ax.set(xlabel="h_l", ylabel="v_l", title=f"Level variances, positive part, alpha={alpha}")
        ax.legend()
    a, b = config.E6_A_B[0]
    for alpha in config.ALPHAS:
        part = [r for r in windows if r["alpha"] == alpha and r["scheme"] == "positive" and (r["A"], r["B"]) == (a, b)]
        axes[-2].plot([r["C_n"] for r in part], [r["sum_sqrt_v"] for r in part], marker="o",
                      label=f"sum sqrt(v_l), alpha={alpha}")
        axes[-2].plot([r["C_n"] for r in part], [r["C2_max_v"] for r in part], marker="s", linestyle="--",
                      label=f"C_n^2 max v_l, alpha={alpha}")
        cond = [r for r in conditional
                if r["alpha"] == alpha and r["scheme"] == "positive" and (r["A"], r["B"]) == (a, b)]
        axes[-1].plot([r["C_n"] for r in cond], [r["E_Var_fine_given_coarse"] for r in cond], marker="o",
                      label=f"alpha={alpha}")
    axes[-2].set(xlabel="C_n", ylabel="value", title=f"Window quantities, A={a:g}, B={b:g}")
    axes[-1].set(xlabel="C_n", ylabel="E Var(Y^{h_B}_T | G_A)", title=f"Theorem 7.2, A={a:g}, B={b:g}")
    for ax in axes[-2:]:
        ax.set_ylim(bottom=0.0)
        ax.legend(fontsize=8)
    save_figure(fig, "exp6_multilevel")


def main(full: bool = False) -> None:
    """Run the experiment and write the tables, the figure and the headline metrics."""
    start = time.time()
    levels = level_rows(full)
    write_table("exp6_level_variances", levels)
    conditional = conditional_rows(full)
    write_table("exp6_conditional_variance", conditional)
    powers = power_law_rows(levels)
    write_table("exp6_power_laws", powers)
    rates = rate_rows(levels)
    write_table("exp6_rates", rates)
    windows = window_rows(levels)
    write_table("exp6_windows", windows)
    telescoping = check_telescoping(levels, windows, conditional)
    write_table("exp6_telescoping", telescoping)
    plot(levels, windows, conditional)

    growth = []
    for a, beta in config.E6_POWER_LAWS:
        for p0 in config.E6_P0_VALUES:
            for alpha in config.ALPHAS:
                for scheme, _ in SCHEMES:
                    part = [r["sup_normalised"] for r in powers if (r["a"], r["beta"], r["P0"], r["alpha"], r["scheme"])
                            == (a, beta, p0, alpha, scheme)]
                    growth.append({"a": a, "beta": beta, "P0": p0, "alpha": alpha, "scheme": scheme,
                                   "sup_ratio_last_over_first": part[-1] / part[0],
                                   "increasing": bool(np.all(np.diff(part) > 0))})
    write_table("exp6_power_law_growth", growth)
    write_summary("exp6_summary", {
        "paths": config.E6_PATHS_FULL if full else config.E6_PATHS_RUN,
        "bridge_pairs": config.E6_BRIDGE_PAIRS_FULL if full else config.E6_BRIDGE_PAIRS_RUN,
        "min_sum_sqrt_v": min(r["sum_sqrt_v"] for r in windows),
        "min_C2_max_v": min(r["C2_max_v"] for r in windows),
        "min_E_Var_fine_given_coarse": min(r["E_Var_fine_given_coarse"] for r in conditional),
        "work_over_eps2_eAC_range": [min(r["work_over_eps2_eAC"] for r in windows),
                                     max(r["work_over_eps2_eAC"] for r in windows)],
        "power_laws_with_increasing_constant": sum(g["increasing"] for g in growth),
        "power_laws_tested": len(growth),
        "telescoping_holds": all(r["holds"] for r in telescoping),
        "runtime_seconds": time.time() - start,
    })


if __name__ == "__main__":
    main(parse_full_flag(__doc__))
