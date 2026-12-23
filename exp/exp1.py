"""Brownian information of terminal and integrated variance (Theorem 2.1, Corollary 2.2, Theorem B.2)."""

import math
import time

import numpy as np

from src import config
from src.coupling import bridge_conditional_error
from src.kernel import admissibility_report, boundary_constant, ell_value, frozen_bridge_variance
from src.reporting import (fit_slope, kernel_for, new_figure, parse_full_flag, save_figure, write_summary,
                           write_table)
from src.schemes import euler_coefficients

TARGETS = ("terminal", "integrated")


def z_grid_sizes(c_n: float, n_fine: int) -> dict[float, int]:
    """Feasible grids N = ceil(e^{z C_n}) with at least E1_Z_MIN_SUBSTEPS fine steps per cell."""
    sizes = {}
    for z in config.E1_Z_VALUES:
        n = math.ceil(math.exp(z * c_n))
        if n <= n_fine // config.E1_Z_MIN_SUBSTEPS:
            sizes[z] = n
    return sizes


def error_table(n_fine: int, n_pairs: int) -> tuple[list[dict], list[dict]]:
    """E_n(N) for every alpha, (x_0, lambda), C_n and observation grid."""
    rows, kernels = [], []
    for alpha in config.ALPHAS:
        for c_n in config.E1_C_VALUES:
            kernel = kernel_for(alpha, c_n)
            kernels.append({"alpha": alpha, **admissibility_report(kernel, config.HORIZON)})
            z_sizes = z_grid_sizes(c_n, n_fine)
            cells = sorted({2**k for k in config.E1_GRID_LOG2} | set(z_sizes.values()))
            for x0, lam in config.E1_VARIANTS:
                start = time.time()
                coef = euler_coefficients(kernel, n_fine, config.HORIZON, config.B_DRIFT, x0, lam, config.NU)
                out = bridge_conditional_error(coef, cells, n_pairs, config.SEED, n_chunks=config.N_CHUNKS)
                b_partial = config.B_DRIFT + x0 * float(ell_value(kernel, config.HORIZON))
                for i, n in enumerate(cells):
                    row = {"alpha": alpha, "x0": x0, "lambda": lam, "C_n": c_n, "N": n,
                           "z": math.log(n) / c_n, "eta_n": kernel.eta_n, "b_partial_n": b_partial,
                           "from_z_grid": ";".join(str(z) for z, m in z_sizes.items() if m == n)}
                    for target in TARGETS:
                        row[f"E_{target}"] = out[target][i]
                        row[f"se_{target}"] = out[f"{target}_se"][i]
                    rows.append(row)
                print(f"alpha={alpha} C={c_n} x0={x0} lam={lam}: {time.time() - start:.1f}s", flush=True)
    return rows, kernels


def linear_bridge_rows(rows: list[dict]) -> list[dict]:
    """Frozen-coefficient bridge variance next to E_n(N) on every grid of the basic model."""
    out = []
    for row in rows:
        if row["x0"] == 0 and row["lambda"] == 0:
            kernel = kernel_for(row["alpha"], row["C_n"])
            variance = frozen_bridge_variance(kernel, int(row["N"]), config.B_DRIFT, config.HORIZON, config.NU)
            out.append({"alpha": row["alpha"], "C_n": row["C_n"], "N": int(row["N"]),
                        "E_terminal": row["E_terminal"], "frozen_bridge_variance": variance,
                        "ratio": variance / row["E_terminal"]})
    return out


def select(rows: list[dict], **keys: float) -> list[dict]:
    """Rows matching all ``keys``, ordered by N."""
    return sorted((r for r in rows if all(r[k] == v for k, v in keys.items())), key=lambda r: r["N"])


def minimal_count(n: np.ndarray, error: np.ndarray, target: float) -> float:
    """Smallest N with E_n(N) <= target, log-linear between the simulated grids (nan if not bracketed)."""
    below = np.nonzero(error <= target)[0]
    if below.size == 0 or below[0] == 0:
        return float("nan")
    i = below[0]
    weight = (math.log(error[i - 1]) - math.log(target)) / (math.log(error[i - 1]) - math.log(error[i]))
    return float(math.exp(math.log(n[i - 1]) + weight * math.log(n[i] / n[i - 1])))


def analyse(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Fixed-z values (part 1, eq (4)), slopes (eq (6), Theorem B.2) and minimal counts (eq (7))."""
    z_rows, slope_rows, count_rows = [], [], []
    for alpha in config.ALPHAS:
        for x0, lam in config.E1_VARIANTS:
            b_partial, gamma_t = boundary_constant(alpha, config.B_DRIFT, x0, config.HORIZON, config.NU)
            for c_n in config.E1_C_VALUES:
                sub = select(rows, alpha=alpha, x0=x0, **{"lambda": lam}, C_n=c_n)
                n = np.array([r["N"] for r in sub], dtype=float)
                eta = sub[0]["eta_n"]
                gamma_n = 2.0 * sub[0]["b_partial_n"] / config.NU**2
                head = {"alpha": alpha, "x0": x0, "lambda": lam, "C_n": c_n, "gamma_T": gamma_t,
                        "gamma_T_n": gamma_n}
                for target in TARGETS:
                    error = np.array([r[f"E_{target}"] for r in sub])
                    h = config.HORIZON / n
                    mesh_bound = h**2 / np.maximum(h, eta) ** (1 + 2 * alpha)
                    coarse, fine = h >= eta, h <= eta
                    slope_rows.append({
                        **head, "target": target,
                        "slope_logE_logN": fit_slope(n[n >= 4], error[n >= 4]),
                        "predicted_slope": -gamma_n / c_n,
                        "slope_h_coarse": fit_slope(h[coarse & (n >= 4)], error[coarse & (n >= 4)]),
                        "slope_h_fine": fit_slope(h[fine], error[fine]),
                        "mesh_bound_slope_coarse": 1 - 2 * alpha,
                        "min_E_over_mesh_bound": float(np.min(error / mesh_bound)),
                    })
                    for r in sub:
                        for z in filter(None, r["from_z_grid"].split(";")):
                            z_rows.append({**head, "target": target, "z": float(z), "N": r["N"],
                                           "E": r[f"E_{target}"], "ratio_minus_logE_over_z":
                                           -math.log(r[f"E_{target}"]) / float(z)})
                    z_rows.append({**head, "target": target, "z": math.log(n[-1]) / c_n, "N": int(n[-1]),
                                   "E": error[-1], "largest_N": 1,
                                   "ratio_minus_logE_over_z": -math.log(error[-1]) / (math.log(n[-1]) / c_n)})
                    for r_exp in config.E1_R_VALUES:
                        count = minimal_count(n, error, c_n**-r_exp)
                        count_rows.append({
                            **head, "target": target, "r": r_exp, "eps_n": c_n**-r_exp, "N_n": count,
                            "normalised_log_N": math.log(count) / (c_n * math.log(c_n)),
                            "predicted_limit": config.NU**2 * r_exp / (2 * b_partial),
                        })
    return z_rows, slope_rows, count_rows


def proxy_study(n_fine: int) -> list[dict]:
    """Sub-mesh refinement of the Euler proxy: E_n(N) with M and 2M fine cells."""
    rows = []
    cells = [1, 16, 128, 1024]
    for alpha in config.ALPHAS:
        for c_n in config.E1_PROXY_CHECK_C:
            kernel = kernel_for(alpha, c_n)
            results = []
            for m in (n_fine, 2 * n_fine):
                coef = euler_coefficients(kernel, m, config.HORIZON, config.B_DRIFT, 0.0, 0.0, config.NU)
                results.append(bridge_conditional_error(coef, cells, config.E1_PROXY_PAIRS, config.SEED,
                                                        n_chunks=config.N_CHUNKS))
            coarse, fine = results
            for i, n in enumerate(cells):
                for target in TARGETS:
                    combined = math.hypot(coarse[f"{target}_se"][i], fine[f"{target}_se"][i])
                    rows.append({"alpha": alpha, "C_n": c_n, "N": n, "target": target, "M": n_fine,
                                 "E_M": coarse[target][i], "E_2M": fine[target][i],
                                 "relative_difference": coarse[target][i] / fine[target][i] - 1,
                                 "difference_in_se": (coarse[target][i] - fine[target][i]) / combined})
    return rows


def local_slope_study(implicit: bool) -> list[dict]:
    """Local slopes d log E_n(N) / d log N between consecutive grids, for two proxy meshes.

    ``implicit`` replaces the positive-part Euler proxy by the drift-implicit square-root
    proxy, defined for nu^2 C_n <= 4 b.
    """
    rows = []
    cells = list(config.E1_LOCAL_CELLS)
    proxy = "drift-implicit" if implicit else "positive-part Euler"
    for alpha in config.ALPHAS:
        for c_n in config.E1_LOCAL_C:
            kernel = kernel_for(alpha, c_n)
            gamma_t = boundary_constant(alpha, config.B_DRIFT, 0.0, config.HORIZON, config.NU)[1]
            for level in config.E1_LOCAL_MESH_LOG2:
                coef = euler_coefficients(kernel, 2**level, config.HORIZON, config.B_DRIFT, 0.0, 0.0, config.NU)
                out = bridge_conditional_error(coef, cells, config.E1_LOCAL_PAIRS, config.SEED + 7,
                                               n_chunks=config.N_CHUNKS, implicit=implicit)
                for target in TARGETS:
                    for i in range(len(cells) - 1):
                        slope = math.log(out[target][i + 1] / out[target][i]) / math.log(cells[i + 1] / cells[i])
                        rows.append({"proxy": proxy, "alpha": alpha, "C_n": c_n, "target": target, "M": 2**level,
                                     "N_low": cells[i], "N_high": cells[i + 1], "E_low": out[target][i],
                                     "E_high": out[target][i + 1], "local_slope": slope,
                                     "predicted_slope": -gamma_t / c_n})
            print(f"local slopes {proxy} alpha={alpha} C={c_n} done", flush=True)
    return rows


def plot(rows: list[dict], z_rows: list[dict]) -> None:
    """E_n(N) against N for every C_n, and E_n(ceil(e^{z C_n})) against C_n."""
    for target in TARGETS:
        fig, axes = new_figure(2 * len(config.ALPHAS), 4.5)
        for k, alpha in enumerate(config.ALPHAS):
            ax = axes[k]
            for c_n in config.E1_C_VALUES:
                sub = select(rows, alpha=alpha, x0=0.0, **{"lambda": 0.0}, C_n=c_n)
                ax.loglog([r["N"] for r in sub], [r[f"E_{target}"] for r in sub], "o-", ms=3, label=f"C_n={c_n:g}")
            ax.set(title=f"alpha={alpha}, basic model", xlabel="observation cells N", ylabel=f"E_n(N), {target}")
            ax.legend(fontsize=7)
            ax = axes[len(config.ALPHAS) + k]
            for z in config.E1_Z_VALUES:
                sub = sorted((r for r in z_rows if r["alpha"] == alpha and r["x0"] == 0 and r["lambda"] == 0
                              and r["target"] == target and r["z"] == z and "largest_N" not in r),
                             key=lambda r: r["C_n"])
                ax.semilogy([r["C_n"] for r in sub], [r["E"] for r in sub], "o-", label=f"z={z}")
            ax.set(title=f"alpha={alpha}, N=ceil(exp(z C_n))", xlabel="C_n", ylabel=f"E_n(N), {target}")
            ax.legend(fontsize=7)
        save_figure(fig, f"exp1_information_{target}")


def main() -> None:
    """Run the experiment and write its tables, figures and summary."""
    full = parse_full_flag(__doc__)
    n_fine = config.E1_FINE_CELLS_FULL if full else config.E1_FINE_CELLS_RUN
    n_pairs = config.E1_PAIRS_FULL if full else config.E1_PAIRS_RUN
    start = time.time()
    rows, kernels = error_table(n_fine, n_pairs)
    z_rows, slope_rows, count_rows = analyse(rows)
    write_table("exp1_kernel_conditions", kernels)
    write_table("exp1_errors", rows)
    write_table("exp1_fixed_z", z_rows)
    write_table("exp1_linear_bridge", linear_bridge_rows(rows))
    write_table("exp1_slopes", slope_rows)
    write_table("exp1_minimal_counts", count_rows)
    write_table("exp1_proxy_refinement", proxy_study(n_fine))
    write_table("exp1_local_slopes", local_slope_study(implicit=False) + local_slope_study(implicit=True))
    plot(rows, z_rows)
    write_summary("exp1_summary", {"fine_cells": n_fine, "path_pairs": n_pairs, "full": full,
                                   "runtime_seconds": time.time() - start})


if __name__ == "__main__":
    main()
