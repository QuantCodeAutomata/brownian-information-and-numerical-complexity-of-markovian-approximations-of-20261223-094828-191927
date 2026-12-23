"""Terminal splitting stages and shrinking-strike variance puts (Theorem 6.12, Proposition 6.13, Section 6.6).

The law of X_T^n is obtained from the exact Laplace transform (Theorem 6.4), so
the reference window probabilities and put prices need no time discretisation.
"""

import math
import time
from functools import partial

import numpy as np

from src import config
from src.cir import simulate_frozen_memory
from src.kernel import Kernel
from src.reporting import kernel_for, new_figure, parse_full_flag, save_figure, write_summary, write_table
from src.splitting import (drift_flow, drift_lower_bound, pure_diffusion_sample, pure_diffusion_window,
                           shinozaki_first_sc_state, simulate_strang)
from src.transforms import exact_transform, frozen_memory_transform, put_price, window_probability


def model() -> dict[str, float]:
    """Basic model x_0 = lambda = 0."""
    return {"horizon": config.HORIZON, "b": config.B_DRIFT, "x0": 0.0, "lam": 0.0, "nu": config.NU}


def reference_transform(kernel: Kernel):
    """q -> E exp(-q X_T^n)."""
    return partial(exact_transform, kernel, n_steps=config.RICCATI_STEPS, **model())


def reference_rows() -> list[dict]:
    """P(X_T^n <= K) and K^{-1} E(K - X_T^n)^+ for K = e^{-theta C_n}, exact and frozen-memory."""
    rows = []
    for alpha in config.ALPHAS:
        for c_n in config.E7_C_VALUES:
            start = time.time()
            kernel = kernel_for(alpha, c_n)
            exact = reference_transform(kernel)
            frozen = partial(frozen_memory_transform, kernel, n_steps=config.E7_MC_STEPS, **model())
            for theta in config.E7_THETAS:
                strike = math.exp(-theta * c_n)
                p, p_frozen = window_probability(exact, strike), window_probability(frozen, strike)
                put, put_frozen = put_price(exact, strike), put_price(frozen, strike)
                rows.append({"alpha": alpha, "C_n": c_n, "theta": theta, "K_n": strike, "p_window": p,
                             "put_normalised": put, "put_over_window": put / p, "frozen_N": config.E7_MC_STEPS,
                             "p_window_frozen": p_frozen, "put_normalised_frozen": put_frozen})
            print(f"reference alpha={alpha} C={c_n}: {time.time() - start:.1f}s", flush=True)
    return rows


def put_convergence_rows(c_values: tuple[float, ...], thetas: tuple[float, ...]) -> list[dict]:
    """Exact normalised put over window probability as C_n grows (Proposition 6.13: limit 1)."""
    rows = []
    for alpha in config.ALPHAS:
        for theta in thetas:
            for c_n in c_values:
                transform = reference_transform(kernel_for(alpha, c_n))
                strike = math.exp(-theta * c_n)
                p, put = window_probability(transform, strike), put_price(transform, strike)
                rows.append({"alpha": alpha, "theta": theta, "C_n": c_n, "p_window": p,
                             "put_normalised": put, "put_over_window": put / p})
    return rows


def monte_carlo_rows(n_paths: int) -> list[dict]:
    """Sampled frozen-memory window probability and put price (cross-check of the transforms)."""
    rows = []
    for alpha in config.ALPHAS:
        for c_n in config.E7_C_VALUES:
            kernel = kernel_for(alpha, c_n)
            terminal = simulate_frozen_memory(kernel, config.E7_MC_STEPS, n_paths=n_paths, seed=config.SEED + 71,
                                              n_chunks=config.N_CHUNKS, **model())["terminal"]
            for theta in config.E7_THETAS:
                strike = math.exp(-theta * c_n)
                payoff = np.maximum(strike - terminal, 0.0) / strike
                rows.append({"alpha": alpha, "C_n": c_n, "theta": theta, "paths": n_paths,
                             "p_window_mc": float(np.mean(terminal <= strike)),
                             "put_normalised_mc": float(payoff.mean()),
                             "put_se": float(payoff.std(ddof=1) / math.sqrt(n_paths))})
    return rows


def necessary_drift_steps(kernel: Kernel, strike: float) -> float:
    """Smallest N for which the drift-flow lower bound over tau = T/N does not exceed ``strike``."""
    level = strike * kernel.d_n / (kernel.c_n * config.B_DRIFT)
    if level >= 1.0:
        return 1.0
    return math.ceil(config.HORIZON * kernel.d_n / -math.log1p(-level))


def drift_rows(references: list[dict], n_paths: int) -> list[dict]:
    """Theorem 6.12 part 1: exact drift-flow bound and Strang runs at subexponential step counts."""
    rows = []
    rng = np.random.default_rng(config.SEED + 72)
    for alpha in config.ALPHAS:
        for c_n in config.E7_C_VALUES:
            kernel = kernel_for(alpha, c_n)
            for n_steps in config.E7_STEP_COUNTS:
                tau = config.HORIZON / n_steps / 2.0
                matrix, offset = drift_flow(kernel, tau, config.B_DRIFT)
                bound = drift_lower_bound(kernel, tau, config.B_DRIFT)
                inputs = rng.exponential(1.0, size=(1000, offset.size))
                inputs[0] = 0.0
                from_inputs = (inputs @ matrix.T + offset)[:, 0]
                terminal = simulate_strang(kernel, n_steps, config.HORIZON, config.B_DRIFT, config.NU, n_paths,
                                           config.SEED + 73, n_chunks=config.N_CHUNKS)
                for theta in config.E7_THETAS:
                    ref = next(r for r in references
                               if (r["alpha"], r["C_n"], r["theta"]) == (alpha, c_n, theta))
                    strike = ref["K_n"]
                    put = float(np.mean(np.maximum(strike - terminal, 0.0)) / strike)
                    needed = necessary_drift_steps(kernel, strike)
                    rows.append({"alpha": alpha, "C_n": c_n, "theta": theta, "N": n_steps, "tau": tau,
                                 "bound": bound, "flow_min_over_inputs": float(from_inputs.min()),
                                 "bound_holds": bool(from_inputs.min() >= bound * (1 - 1e-10)),
                                 "strang_min_terminal": float(terminal.min()), "K_n": strike,
                                 "P_strang_window": float(np.mean(terminal <= strike)), "put_strang": put,
                                 "put_reference": ref["put_normalised"],
                                 "relative_put_error": abs(put / ref["put_normalised"] - 1.0),
                                 "N_necessary": needed,
                                 "N_necessary_over_C_e_theta_C": needed / (c_n * math.exp(theta * c_n))})
            print(f"drift stage alpha={alpha} C={c_n} done", flush=True)
    return rows


def pure_diffusion_rows(n_draws: int) -> list[dict]:
    """Theorem 6.12 part 2: P(V <= a) - P(V = 0) against 2a / (nu^2 C_n^2 tau), by series and by sampling."""
    rows = []
    rng = np.random.default_rng(config.SEED + 74)
    for c_n in config.E7_C_VALUES:
        for n_steps in config.E7_STEP_COUNTS:
            tau = config.HORIZON / n_steps
            s = (config.NU * c_n) ** 2 * tau / 2.0
            inputs = [s * m for m in (0.1, 1.0, 5.0)] + [0.01, 1.0]
            for theta in config.E7_THETAS:
                a = math.exp(-theta * c_n)
                bound = 2.0 * a / ((config.NU * c_n) ** 2 * tau)
                for x in inputs:
                    series = pure_diffusion_window(x, a, c_n, config.NU, tau)
                    sample = pure_diffusion_sample(x, c_n, config.NU, tau, n_draws, rng)
                    mc = float(np.mean((sample <= a) & (sample > 0.0)))
                    rows.append({"C_n": c_n, "N": n_steps, "theta": theta, "a": a, "x": x, "window_series": series,
                                 "window_mc": mc, "bound": bound, "ratio_to_bound": series / bound,
                                 "bound_holds": bool(series <= bound * (1 + 1e-10))})
    return rows


def pure_diffusion_transform(kernel: Kernel, n_steps: int, q: np.ndarray) -> np.ndarray:
    """E exp(-q V) after attaching a pure-diffusion stage of length T/N to the frozen-memory scheme.

    Conditional on the input x the transform is exp(-x q / (1 + s q)), s = nu^2 C_n^2 tau / 2.
    """
    s = (config.NU * kernel.c_n) ** 2 * config.HORIZON / n_steps / 2.0
    return frozen_memory_transform(kernel, q / (1.0 + s * q), n_steps=n_steps, **model())


def two_depth_rows(references: list[dict]) -> list[dict]:
    """Window-mass difference between depths theta_1 < theta_2 after a pure-diffusion terminal stage."""
    rows = []
    theta_1, theta_2 = config.E7_THETAS
    for alpha in config.ALPHAS:
        for c_n in config.E7_C_VALUES:
            kernel = kernel_for(alpha, c_n)
            p_1, p_2 = (next(r["p_window"] for r in references
                             if (r["alpha"], r["C_n"], r["theta"]) == (alpha, c_n, t)) for t in (theta_1, theta_2))
            a_1, a_2 = math.exp(-theta_1 * c_n), math.exp(-theta_2 * c_n)
            needed = (p_1 - p_2) * (config.NU * c_n) ** 2 * config.HORIZON / (2.0 * a_1)
            for n_steps in config.E7_STEP_COUNTS:
                transform = partial(pure_diffusion_transform, kernel, n_steps)
                q_1, q_2 = window_probability(transform, a_1), window_probability(transform, a_2)
                bound = 2.0 * a_1 * n_steps / ((config.NU * c_n) ** 2 * config.HORIZON)
                rows.append({"alpha": alpha, "C_n": c_n, "N": n_steps, "scheme_difference": q_1 - q_2,
                             "reference_difference": p_1 - p_2, "bound": bound,
                             "difference_holds_bound": bool(q_1 - q_2 <= bound + 1e-6),
                             "N_necessary_from_bound": needed,
                             "N_necessary_over_C2_e_theta1_C": needed / (c_n**2 * math.exp(theta_1 * c_n))})
    return rows


def shinozaki_rows() -> list[dict]:
    """Sign of the aggregate state after the first SC half-step of the drift-split NV scheme."""
    rows = []
    for alpha in config.ALPHAS:
        for c_n in config.E7_C_VALUES:
            kernel = kernel_for(alpha, c_n)
            for n_steps in config.E7_STEP_COUNTS:
                state = shinozaki_first_sc_state(kernel, config.HORIZON / n_steps, config.B_DRIFT, config.NU)
                rows.append({"alpha": alpha, "C_n": c_n, "N": n_steps, "state_after_first_SC": state,
                             "negative": bool(state < 0),
                             "condition_C_gt_4b_over_nu2": bool(c_n > 4.0 * config.B_DRIFT / config.NU**2)})
    return rows


def plot(references: list[dict], drift: list[dict], pure: list[dict]) -> None:
    """Puts and windows of the reference, the drift-flow lower bound and the pure-diffusion bound."""
    fig, axes = new_figure(3)
    theta = config.E7_THETAS[0]
    for alpha in config.ALPHAS:
        part = [r for r in references if r["alpha"] == alpha and r["theta"] == theta]
        cs = [r["C_n"] for r in part]
        axes[0].plot(cs, [r["p_window"] for r in part], marker="o", label=f"P(X<=K), alpha={alpha}")
        axes[0].plot(cs, [r["put_normalised"] for r in part], marker="s", linestyle="--",
                     label=f"put/K, alpha={alpha}")
    axes[0].axhline(0.0, color="black", linestyle=":", label="drift-terminal put")
    axes[0].set(xlabel="C_n", ylabel="value", title=f"Proposition 6.13, theta={theta:g}")
    alpha = config.ALPHAS[0]
    for n_steps in config.E7_STEP_COUNTS:
        part = [r for r in drift if r["alpha"] == alpha and r["theta"] == theta and r["N"] == n_steps]
        axes[1].semilogy([r["C_n"] for r in part], [r["bound"] for r in part], marker="o", label=f"N={n_steps}")
    cs = list(config.E7_C_VALUES)
    axes[1].semilogy(cs, [math.exp(-theta * c) for c in cs], color="black", linestyle=":", label="K_n")
    axes[1].set(xlabel="C_n", ylabel="terminal lower bound", title=f"Theorem 6.12(1), alpha={alpha}")
    axes[2].scatter([r["bound"] for r in pure], [max(r["window_series"], 1e-300) for r in pure], s=8,
                    label="P(0<V<=a)")
    lims = [min(r["bound"] for r in pure), max(r["bound"] for r in pure)]
    axes[2].plot(lims, lims, color="black", linestyle=":", label="bound")
    axes[2].set(xscale="log", yscale="log", xlabel="2a/(nu^2 C_n^2 tau)", ylabel="window mass",
                title="Theorem 6.12(2)", ylim=(lims[0] * 1e-4, lims[1] * 10))
    for ax in axes:
        ax.legend(fontsize=7)
    save_figure(fig, "exp7_splitting")


def main(full: bool = False) -> None:
    """Run the experiment and write the tables, the figure and the headline metrics."""
    start = time.time()
    n_paths = config.E7_MC_PATHS_FULL if full else config.E7_MC_PATHS
    references = reference_rows()
    write_table("exp7_reference_puts", references)
    convergence = put_convergence_rows(config.E7_PUT_C_VALUES, config.E7_PUT_THETAS)
    write_table("exp7_put_convergence", convergence)
    sampled = monte_carlo_rows(n_paths)
    write_table("exp7_frozen_monte_carlo", sampled)
    drift = drift_rows(references, config.E7_STRANG_PATHS_FULL if full else config.E7_STRANG_PATHS)
    write_table("exp7_drift_terminal", drift)
    pure = pure_diffusion_rows(config.E7_PURE_DIFFUSION_DRAWS)
    write_table("exp7_pure_diffusion", pure)
    depths = two_depth_rows(references)
    write_table("exp7_two_depths", depths)
    shinozaki = shinozaki_rows()
    write_table("exp7_shinozaki", shinozaki)
    plot(references, drift, pure)
    write_summary("exp7_summary", {
        "drift_bound_holds": all(r["bound_holds"] for r in drift),
        "strang_min_above_bound": all(r["strang_min_terminal"] >= r["bound"] * (1 - 1e-10) for r in drift),
        "strang_put_max": max(r["put_strang"] for r in drift),
        "strang_cases_bound_above_strike": sum(r["bound"] > r["K_n"] for r in drift),
        "strang_cases": len(drift),
        "strang_put_max_where_bound_above_strike": max(
            (r["put_strang"] for r in drift if r["bound"] > r["K_n"]), default=None),
        "pure_diffusion_bound_holds": all(r["bound_holds"] for r in pure),
        "pure_diffusion_max_ratio_to_bound": max(r["ratio_to_bound"] for r in pure),
        "two_depth_bound_holds": all(r["difference_holds_bound"] for r in depths),
        "put_over_window_range": [min(r["put_over_window"] for r in references),
                                  max(r["put_over_window"] for r in references)],
        "put_over_window_increases_with_C": all(
            a["put_over_window"] < b["put_over_window"] for a, b in zip(convergence, convergence[1:])
            if (a["alpha"], a["theta"]) == (b["alpha"], b["theta"])),
        "put_over_window_at_largest_C": [r["put_over_window"] for r in convergence
                                         if r["C_n"] == max(config.E7_PUT_C_VALUES)],
        "shinozaki_negative_iff_condition": all(r["negative"] == r["condition_C_gt_4b_over_nu2"]
                                                for r in shinozaki),
        "runtime_seconds": time.time() - start,
    })


if __name__ == "__main__":
    main(parse_full_flag(__doc__))
