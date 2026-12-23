"""Strong convergence of the Euler schemes (31) (Theorem 5.3, Proposition 5.2, Lemma 5.1)."""

import time

import numpy as np

from src import config
from src.coupling import coupled_hierarchy
from src.kernel import Kernel, ell_value, kernel_value
from src.reporting import (fit_slope, kernel_for, new_figure, parse_full_flag, save_figure, write_summary,
                           write_table)
from src.schemes import euler_coefficients, response_kernel, simulate_moments

VARIANTS = ((0.0, 0.0), (config.X0_GENERAL, config.LAMBDA_GENERAL))
SCHEMES = (("positive", True), ("signed", False))


def rate_exponent(kernel: Kernel, x0: float) -> float:
    """xi / (1 + xi) with xi = 2 b_partial,n(T) / (nu^2 C_n)."""
    b_partial = config.B_DRIFT + x0 * float(ell_value(kernel, config.HORIZON))
    xi = 2.0 * b_partial / (config.NU**2 * kernel.c_n)
    return xi / (1.0 + xi)


def strong_errors(kernel: Kernel, x0: float, lam: float, n_paths: int) -> list[dict]:
    """Terminal mean-square and uniform mean errors against a fine positive-part reference."""
    levels = config.E2_LEVELS_LOG2
    ref_level = max(levels) + config.E2_REF_EXTRA_LEVELS

    def coefficients(level: int):
        return euler_coefficients(kernel, 2**level, config.HORIZON, config.B_DRIFT, x0, lam, config.NU)

    meshes = [(level, name, positive) for name, positive in SCHEMES for level in levels]
    coefs = [coefficients(ref_level)] + [coefficients(level) for level, _, _ in meshes]
    out = coupled_hierarchy(coefs, [True] + [p for _, _, p in meshes], n_paths, config.SEED,
                            n_chunks=config.N_CHUNKS)
    reference = out["terminal"][:, 0]
    rows = []
    for k, (level, name, _) in enumerate(meshes, start=1):
        squared = (reference - out["terminal"][:, k]) ** 2
        rows.append({"scheme": name, "level": level, "h": config.HORIZON / 2**level,
                     "terminal_mse": float(squared.mean()),
                     "terminal_mse_se": float(squared.std(ddof=1) / np.sqrt(n_paths)),
                     "uniform_mean_error": float(out["abs_error"][k].max()),
                     "d_n_h": kernel.d_n * config.HORIZON / 2**level,
                     "h_in_proven_range": bool(config.HORIZON / 2**level <= np.exp(-4 * kernel.c_n))})
    return rows


def reference_check(kernel: Kernel, n_paths: int) -> list[dict]:
    """Compare the reference h_ref with h_ref / 2 and the errors they imply at two coarse meshes."""
    ref_level = max(config.E2_LEVELS_LOG2) + config.E2_REF_EXTRA_LEVELS
    levels = [ref_level + 1, ref_level, config.E2_LEVELS_LOG2[0], config.E2_LEVELS_LOG2[-1]]
    coefs = [euler_coefficients(kernel, 2**lv, config.HORIZON, config.B_DRIFT, 0.0, 0.0, config.NU)
             for lv in levels]
    y = coupled_hierarchy(coefs, [True] * 4, n_paths, config.SEED + 1, n_chunks=config.N_CHUNKS)["terminal"]
    rows = []
    for k, level in ((2, levels[2]), (3, levels[3])):
        fine, coarse = np.mean((y[:, 0] - y[:, k]) ** 2), np.mean((y[:, 1] - y[:, k]) ** 2)
        rows.append({"C_n": kernel.c_n, "level": level, "mse_vs_half_h_ref": float(fine),
                     "mse_vs_h_ref": float(coarse), "relative_difference": float(coarse / fine - 1),
                     "reference_gap_mse": float(np.mean((y[:, 0] - y[:, 1]) ** 2))})
    return rows


def moment_checks(kernel: Kernel, positive: bool, n_paths: int) -> list[dict]:
    """Uniform moments, increment bounds and the sigma_0 increment bound of Proposition 5.2."""
    rows = []
    for level in config.E2_MOMENT_LEVELS_LOG2:
        coef = euler_coefficients(kernel, 2**level, config.HORIZON, config.B_DRIFT, 0.0, 0.0, config.NU)
        out = simulate_moments(coef, n_paths, config.SEED + 2, positive, config.E2_MOMENT_ORDERS,
                               n_chunks=config.N_CHUNKS)
        weights = out["block_size"] / out["block_size"].sum()
        moment = np.tensordot(weights, out["moment"], 1)
        increment = np.tensordot(weights, out["increment"], 1)
        sigma_increment = weights @ out["sigma_increment"]
        scale = kernel.d_n * coef.h + kernel.c_n * np.sqrt(coef.h)
        for k, p in enumerate(config.E2_MOMENT_ORDERS):
            norm = float(increment[k].max() ** (1.0 / p))
            rows.append({"level": level, "h": coef.h, "p": p, "max_moment": float(moment[k].max()),
                         "max_increment_norm": norm, "increment_over_bound": norm / scale,
                         "sigma_increment": float(sigma_increment.max()),
                         "sigma_increment_over_bound": float(sigma_increment.max()
                                                             / ((kernel.d_n + kernel.c_n**2) * coef.h))})
    return rows


def response_check(kernel: Kernel) -> list[dict]:
    """max_j |G_j^0 - k_n(jh)/C_n| against 2 d_n h (Lemma 5.1, a = d_n)."""
    rows = []
    for level in config.E2_LEVELS_LOG2:
        n = 2**level
        h = config.HORIZON / n
        if kernel.d_n * h > 1.0:
            continue
        g = response_kernel(kernel, n, config.HORIZON)
        gap = float(np.max(np.abs(g - kernel_value(kernel, h * np.arange(n + 1)) / kernel.c_n)))
        rows.append({"alpha": kernel.alpha, "C_n": kernel.c_n, "level": level, "h": h, "max_gap": gap,
                     "bound_2dh": 2 * kernel.d_n * h, "gap_over_bound": gap / (2 * kernel.d_n * h)})
    return rows


def fitted_slopes(rows: list[dict]) -> list[dict]:
    """Log-log slopes in h over the levels with d_n h <= 1 and over the finest five, and the constant of (33)."""
    slopes = []
    keys = sorted({(r["alpha"], r["x0"], r["lambda"], r["C_n"], r["scheme"]) for r in rows})
    for key in keys:
        sub = sorted((r for r in rows if (r["alpha"], r["x0"], r["lambda"], r["C_n"], r["scheme"]) == key),
                     key=lambda r: r["level"])
        sub = [r for r in sub if r["d_n_h"] <= 1.0]
        h = np.array([r["h"] for r in sub])
        row = dict(zip(("alpha", "x0", "lambda", "C_n", "scheme"), key))
        row["predicted_exponent"] = sub[0]["predicted_exponent"]
        for name in ("terminal_mse", "uniform_mean_error"):
            error = np.array([r[name] for r in sub])
            row[f"slope_{name}"] = fit_slope(h, error)
            row[f"slope_{name}_finest5"] = fit_slope(h[-5:], error[-5:])
        bound = h ** row["predicted_exponent"]
        total = np.array([r["terminal_mse"] + r["uniform_mean_error"] for r in sub])
        row["K_needed_coarsest"] = float(total[0] / bound[0])
        row["K_needed_max"] = float(np.max(total / bound))
        row["K_needed_finest"] = float(total[-1] / bound[-1])
        slopes.append(row)
    return slopes


def plot(rows: list[dict]) -> None:
    """Errors against h for the basic model, positive-part scheme."""
    for name, label in (("terminal_mse", "E|X_T - Y_T|^2"), ("uniform_mean_error", "sup_t E|X_t - Y_t|")):
        fig, axes = new_figure(len(config.ALPHAS))
        for ax, alpha in zip(axes, config.ALPHAS):
            for c_n in config.E2_C_VALUES:
                sub = [r for r in rows if r["alpha"] == alpha and r["C_n"] == c_n and r["x0"] == 0
                       and r["scheme"] == "positive"]
                h = np.array([r["h"] for r in sub])
                line, = ax.loglog(h, [r[name] for r in sub], "o-", ms=3, label=f"C_n={c_n:g}")
                exponent = sub[0]["predicted_exponent"]
                ax.loglog(h, sub[0][name] * (h / h[0]) ** exponent, "--", color=line.get_color(), lw=0.8)
            ax.set(title=f"alpha={alpha} (dashed: h^(xi/(1+xi)))", xlabel="h", ylabel=label)
            ax.legend(fontsize=7)
        save_figure(fig, f"exp2_{name}")


def main() -> None:
    """Run the experiment and write its tables, figures and summary."""
    full = parse_full_flag(__doc__)
    n_paths = config.E2_PATHS_FULL if full else config.E2_PATHS_RUN
    start = time.time()
    error_rows, moment_rows, response_rows, check_rows = [], [], [], []
    for alpha in config.ALPHAS:
        for c_n in config.E2_C_VALUES:
            kernel = kernel_for(alpha, c_n)
            for x0, lam in VARIANTS:
                head = {"alpha": alpha, "x0": x0, "lambda": lam, "C_n": c_n,
                        "predicted_exponent": rate_exponent(kernel, x0)}
                error_rows += [{**head, **r} for r in strong_errors(kernel, x0, lam, n_paths)]
            for name, positive in SCHEMES:
                moment_rows += [{"alpha": alpha, "C_n": c_n, "scheme": name, **r}
                                for r in moment_checks(kernel, positive, config.E2_MOMENT_PATHS)]
            response_rows += response_check(kernel)
            if c_n in config.E2_REF_CHECK_C:
                check_rows += [{"alpha": alpha, **r} for r in reference_check(kernel, config.E2_REF_CHECK_PATHS)]
            print(f"alpha={alpha} C={c_n} done at {time.time() - start:.0f}s", flush=True)
    write_table("exp2_errors", error_rows)
    write_table("exp2_slopes", fitted_slopes(error_rows))
    write_table("exp2_moments", moment_rows)
    write_table("exp2_response_kernel", response_rows)
    write_table("exp2_reference_check", check_rows)
    plot(error_rows)
    write_summary("exp2_summary", {"paths": n_paths, "moment_paths": config.E2_MOMENT_PATHS,
                                   "reference_level": max(config.E2_LEVELS_LOG2) + config.E2_REF_EXTRA_LEVELS,
                                   "full": full, "runtime_seconds": time.time() - start})


if __name__ == "__main__":
    main()
