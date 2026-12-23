"""Signed Euler: negative moments, necessary step counts and Wasserstein obstruction (Lemma 6.1, Corollary 6.2)."""

import math
import time
from functools import partial

import numpy as np
from scipy.special import gamma

from src import config
from src.cir import simulate_frozen_memory
from src.kernel import Kernel
from src.reporting import (kernel_for, new_figure, parse_full_flag, save_figure, wilson_interval,
                           write_summary, write_table)
from src.schemes import (conditional_negative_moments, euler_coefficients, simulate_moments,
                         simulate_paths)
from src.transforms import exact_transform, window_probability


def moment_constant(p: float) -> float:
    """K_p = 2^{-p/2} Gamma((1-p)/2) / sqrt(pi) of Lemma 6.1."""
    return float(2.0 ** (-p / 2.0) * gamma((1.0 - p) / 2.0) / math.sqrt(math.pi))


def negative_moment_bound(p: float, j: np.ndarray, c_n: float) -> np.ndarray:
    """K_p^{2(1-2^{-(j-1)})} (nu^2 C_n / b)^{p 2^{-(j-1)}}."""
    weight = 2.0 ** -(np.asarray(j, dtype=float) - 1.0)
    return moment_constant(p) ** (2.0 * (1.0 - weight)) * (config.NU**2 * c_n / config.B_DRIFT) ** (p * weight)


def signed_coefficients(kernel: Kernel, n_steps: int):
    """Scheme (32): basic model, coefficient nu C_n sqrt|Y|."""
    return euler_coefficients(kernel, n_steps, config.HORIZON, config.B_DRIFT, 0.0, 0.0, config.NU)


def moment_rows(n_paths: int) -> tuple[list[dict], list[dict]]:
    """M_j(p) with its bound and the contraction M_{j+1}(p) <= K_p M_j(p/2)."""
    rows, curves = [], []
    orders = tuple(config.E5_P_VALUES) + tuple(p / 2 for p in config.E5_P_VALUES)
    n_steps = config.E5_MOMENT_STEPS
    index = np.arange(1, n_steps + 1)
    for alpha in config.ALPHAS:
        for c_n in config.E5_C_VALUES:
            kernel = kernel_for(alpha, c_n)
            r_h = (config.NU * c_n) ** 2 * config.HORIZON / n_steps
            out = simulate_moments(signed_coefficients(kernel, n_steps), n_paths, config.SEED + 51, False,
                                   (1.0,), neg_orders=orders, r_h=r_h, n_chunks=config.N_CHUNKS)
            mean = np.average(out["negative"], axis=0, weights=out["block_size"])
            median = np.median(out["negative"], axis=0)
            checkpoints = (2, 4, 16, n_steps - 1)
            exact_last = conditional_negative_moments(signed_coefficients(kernel, n_steps), n_paths,
                                                      config.SEED + 57, config.E5_P_VALUES, r_h, checkpoints)
            for k, p in enumerate(config.E5_P_VALUES):
                half = mean[k + len(config.E5_P_VALUES)]
                bound = negative_moment_bound(p, index, c_n)
                conditional = {j: float(values[k].mean()) for j, values in exact_last.items()}
                contraction = median[k, 1:] / (moment_constant(p) * median[k + len(config.E5_P_VALUES), :-1])
                rows.append({
                    "alpha": alpha, "C_n": c_n, "p": p, "N": n_steps, "K_p": moment_constant(p),
                    "M_1": mean[k, 0], "M_2": mean[k, 1], "M_4": mean[k, 3], "M_16": mean[k, 15],
                    "M_N_minus_1": mean[k, -2], "M_N_minus_1_block_median": median[k, -2],
                    "M_2_conditional": conditional[2], "M_4_conditional": conditional[4],
                    "M_16_conditional": conditional[16], "M_N_minus_1_conditional": conditional[n_steps - 1],
                    "max_M_over_bound_j_ge_2": float(np.max(mean[k, 1:] / bound[1:])),
                    "max_median_over_bound_j_ge_2": float(np.max(median[k, 1:] / bound[1:])),
                    "max_conditional_over_bound": float(max(conditional[j] / bound[j - 1] for j in conditional)),
                    "max_median_contraction_ratio": float(contraction.max()),
                    "conditional_contraction_M16": conditional[16] / (moment_constant(p) * half[14]),
                    "M_N_minus_1_over_sqrt_C": mean[k, -2] / math.sqrt(c_n),
                })
                curves.append({"alpha": alpha, "C_n": c_n, "p": p, "j": index, "mean": mean[k], "bound": bound})
            print(f"moments alpha={alpha} C={c_n} done", flush=True)
    return rows, curves


def reference_probability(kernel: Kernel, width: float) -> float:
    """P(X_T^n <= width) from the Riccati transform (Theorem 6.4)."""
    transform = partial(exact_transform, kernel, horizon=config.HORIZON, b=config.B_DRIFT, x0=0.0,
                        lam=0.0, nu=config.NU, n_steps=config.RICCATI_STEPS)
    return window_probability(transform, width)


def threshold_rows(n_paths: int) -> tuple[list[dict], list[dict]]:
    """Window mass of signed Euler over N = ratio C_n^2 / a_n and the empirical threshold N_*."""
    rows, thresholds = [], []
    for alpha in config.ALPHAS:
        for c_n in config.E5_C_VALUES:
            kernel = kernel_for(alpha, c_n)
            for rule, width in (("a_n=exp(-theta C)", math.exp(-config.E5_THETA * c_n)), ("a_n=C^-2", c_n**-2.0)):
                reference = reference_probability(kernel, width)
                scale = c_n**2 / width
                reached = None
                for ratio in config.E5_RATIOS:
                    n_steps = min(max(2, int(math.ceil(ratio * scale))), config.E5_MAX_STEPS)
                    terminal = simulate_paths(signed_coefficients(kernel, n_steps), n_paths, config.SEED + 52,
                                              False, n_chunks=config.N_CHUNKS)["terminal"]
                    hits = int(np.sum(np.abs(terminal) <= width))
                    low, high = wilson_interval(hits, n_paths)
                    r_h = (config.NU * c_n) ** 2 * config.HORIZON / n_steps
                    rows.append({"alpha": alpha, "C_n": c_n, "window": rule, "a_n": width, "ratio": ratio,
                                 "N": n_steps, "p_window": hits / n_paths, "ci_low": low, "ci_high": high,
                                 "p_reference": reference, "p_over_reference": hits / n_paths / reference,
                                 "bound_sqrt_a_over_r_h": math.sqrt(width / r_h),
                                 "p_over_bound": hits / n_paths / math.sqrt(width / r_h)})
                    if reached is None and hits / n_paths >= config.E5_THRESHOLD_FRACTION * reference:
                        reached = (ratio, n_steps)
                thresholds.append({"alpha": alpha, "C_n": c_n, "window": rule, "p_reference": reference,
                                   "N_star": reached[1] if reached else "",
                                   "N_star_over_scale": reached[1] / scale if reached else "",
                                   "reached_at_smallest_ratio": bool(reached and reached[0] == config.E5_RATIOS[0])})
            print(f"threshold alpha={alpha} C={c_n} done", flush=True)
    return rows, thresholds


def wasserstein(x: np.ndarray, y: np.ndarray, p: float) -> float:
    """W_p between two empirical laws of equal size by the quantile coupling."""
    if x.shape != y.shape:
        raise ValueError("samples must have equal size")
    return float(np.mean(np.abs(np.sort(x) - np.sort(y)) ** p) ** (1.0 / p))


def wasserstein_rows(n_paths: int) -> list[dict]:
    """W_p(X_T^n, Y_N) / r_n, its lower bound ||Y_N^-||_p / r_n (X_T^n >= 0) and the sampling floor."""
    rows = []
    for alpha in config.ALPHAS:
        for c_n in config.E5_W_C_VALUES:
            kernel = kernel_for(alpha, c_n)
            samples = [simulate_frozen_memory(kernel, config.E5_REFERENCE_STEPS, config.HORIZON, config.B_DRIFT,
                                              0.0, 0.0, config.NU, n_paths, config.SEED + 53 + i,
                                              n_chunks=config.N_CHUNKS)["terminal"] for i in (0, 1)]
            for zeta in config.E5_ZETAS:
                n_steps = min(int(math.ceil(math.exp(zeta * c_n))), config.E5_MAX_STEPS)
                r_n = (config.NU * c_n) ** 2 * config.HORIZON / n_steps
                terminal = simulate_paths(signed_coefficients(kernel, n_steps), n_paths, config.SEED + 55,
                                          False, n_chunks=config.N_CHUNKS)["terminal"]
                for p in config.E5_W_ORDERS:
                    distance = wasserstein(samples[0], terminal, p)
                    negative = float(np.mean(np.maximum(-terminal, 0.0) ** p) ** (1.0 / p))
                    rows.append({"alpha": alpha, "zeta": zeta, "C_n": c_n, "p": p, "N": n_steps, "r_n": r_n,
                                 "d_n_h": kernel.d_n * config.HORIZON / n_steps, "W_p": distance, "W_floor": wasserstein(samples[0], samples[1], p),
                                 "W_p_over_r_n": distance / r_n, "Wp_pow_over_rn_pow": (distance / r_n) ** p,
                                 "negative_part_norm": negative, "negative_part_norm_over_r_n": negative / r_n})
            print(f"wasserstein alpha={alpha} C={c_n} done", flush=True)
    return rows


def sufficient_rows(n_paths: int) -> list[dict]:
    """Window mass on the mesh h_n = exp(-(1+eps*) nu^2/(2b) C_n omega_n), omega_n = theta C_n."""
    rows = []
    for alpha in config.ALPHAS:
        for c_n in config.E5_SUFFICIENT_C:
            kernel = kernel_for(alpha, c_n)
            omega = config.E5_THETA * c_n
            exponent = (1 + config.E5_EPS_STAR) * config.NU**2 / (2 * config.B_DRIFT) * c_n * omega
            n_steps = min(int(math.ceil(config.HORIZON * math.exp(exponent))), config.E5_MAX_STEPS)
            width = math.exp(-omega)
            terminal = simulate_paths(signed_coefficients(kernel, n_steps), n_paths, config.SEED + 56, False,
                                      n_chunks=config.N_CHUNKS)["terminal"]
            hits = int(np.sum(np.abs(terminal) <= width))
            low, high = wilson_interval(hits, n_paths)
            reference = reference_probability(kernel, width)
            rows.append({"alpha": alpha, "C_n": c_n, "N": n_steps, "a_n": width, "p_window": hits / n_paths,
                         "ci_low": low, "ci_high": high, "p_reference": reference,
                         "relative_difference": hits / n_paths / reference - 1})
    return rows


def plot(curves: list[dict], thresholds: list[dict], distances: list[dict]) -> None:
    """Negative moments, window mass against N and normalised Wasserstein distances."""
    fig, axes = new_figure(len(config.ALPHAS), 5.5)
    for ax, alpha in zip(axes, config.ALPHAS):
        for curve in curves:
            if curve["alpha"] == alpha and curve["p"] == 0.5:
                line, = ax.loglog(curve["j"], curve["mean"], label=f"M_j(0.5), C={curve['C_n']:g}")
                ax.loglog(curve["j"], curve["bound"], "--", color=line.get_color())
        ax.set(title=f"alpha={alpha}: M_j (solid), bound (dashed)", xlabel="j", ylabel="E (r_h/|Y_j|)^0.5")
        ax.legend(fontsize=8)
    save_figure(fig, "exp5_negative_moments")
    fig, axes = new_figure(len(config.ALPHAS), 5.5)
    for ax, alpha in zip(axes, config.ALPHAS):
        for c_n in config.E5_C_VALUES:
            sub = [r for r in thresholds if r["alpha"] == alpha and r["C_n"] == c_n
                   and r["window"] == "a_n=exp(-theta C)"]
            ax.semilogx([r["ratio"] for r in sub], [r["p_over_reference"] for r in sub], "o-", label=f"C={c_n:g}")
        ax.axhline(1.0, color="k", lw=0.8)
        ax.set(title=f"alpha={alpha}, theta={config.E5_THETA}", xlabel="N / (C_n^2 e^{theta C_n})",
               ylabel="P(|Y_N| <= a_n) / P(X_T^n <= a_n)")
        ax.legend(fontsize=8)
    save_figure(fig, "exp5_window_threshold")
    fig, axes = new_figure(len(config.ALPHAS), 5.5)
    for ax, alpha in zip(axes, config.ALPHAS):
        for zeta in config.E5_ZETAS:
            sub = [r for r in distances if r["alpha"] == alpha and r["zeta"] == zeta and r["p"] == 1.0]
            c = [r["C_n"] for r in sub]
            line, = ax.semilogy(c, [r["W_p_over_r_n"] for r in sub], "o-", label=f"W_1/r_n, zeta={zeta:g}")
            ax.semilogy(c, [r["negative_part_norm_over_r_n"] for r in sub], "s--", color=line.get_color(),
                        label=f"E Y^-/r_n, zeta={zeta:g}")
        ax.set(title=f"alpha={alpha}", xlabel="C_n", ylabel="ratio to r_n")
        ax.legend(fontsize=8)
    save_figure(fig, "exp5_wasserstein")


def main() -> None:
    """Run the experiment and write its tables, figures and summary."""
    full = parse_full_flag(__doc__)
    n_paths = config.E5_PATHS_FULL if full else config.E5_PATHS_RUN
    start = time.time()
    moments, curves = moment_rows(n_paths)
    write_table("exp5_negative_moments", moments)
    windows, thresholds = threshold_rows(n_paths)
    write_table("exp5_window_sweep", windows)
    write_table("exp5_thresholds", thresholds)
    distances = wasserstein_rows(n_paths)
    write_table("exp5_wasserstein", distances)
    write_table("exp5_sufficient_mesh", sufficient_rows(n_paths))
    plot(curves, windows, distances)
    write_summary("exp5_summary", {"full": full, "paths": n_paths, "runtime_seconds": time.time() - start})


if __name__ == "__main__":
    main()
