"""Boundary law of the frozen-memory and conditional-mean CIR schemes (Theorems 2.3, 6.6-6.11, Corollary 6.10).

The law of X_T^n and of both schemes is affine, so window probabilities and the
joint transforms are obtained from exact Laplace transforms; sampling is used for
the Euler comparison, the cross-checks and the residual bounds (44)-(45).
"""

import math
import time
from functools import partial

import numpy as np

from src import config
from src.cir import coupled_residual, simulate_conditional_mean, simulate_frozen_memory
from src.kernel import Kernel
from src.reporting import kernel_for, new_figure, parse_full_flag, save_figure, write_summary, write_table
from src.schemes import euler_coefficients, simulate_paths
from src.transforms import (conditional_mean_transform, exact_transform, frozen_memory_transform,
                            window_probability)

VARIANTS = {"basic": (0.0, 0.0), "general": (config.X0_GENERAL, config.LAMBDA_GENERAL)}


def scheme_exponent(scheme: str, alpha: float) -> float:
    """Exponent of N_n = ceil(C_n^exponent) in Theorem 2.3."""
    return (2.0 / alpha - 1.0 if scheme == "frozen" else 3.0 / (2.0 * alpha)) + config.E4_GAMMA


def scheme_steps(scheme: str, alpha: float, c_n: float, full: bool) -> tuple[int, int]:
    """Prescribed and executed step counts."""
    prescribed = config.boundary_step_count(scheme_exponent(scheme, alpha), c_n)
    if full:
        cap = config.E4_MAX_STEPS_FULL
    else:
        cap = config.E4_MAX_STEPS_RUN if scheme == "frozen" else config.E4_COND_MAX_STEPS
    return prescribed, min(prescribed, cap)


def widths(c_n: float) -> list[tuple[str, float, float]]:
    """(label, depth theta, window a_n) for the fixed depths and the window a_n = C_n^{-2}."""
    fixed = [(f"theta={t:g}", t, math.exp(-t * c_n)) for t in config.E4_THETAS]
    return fixed + [("a_n=C^-2", 0.0, c_n**-2.0)]


def law_transform(law: str, kernel: Kernel, x0: float, lam: float, n_steps: int = 0):
    """q -> E exp(-q V) for V = X_T^n ("exact") or a scheme terminal value."""
    args = {"horizon": config.HORIZON, "b": config.B_DRIFT, "x0": x0, "lam": lam, "nu": config.NU}
    if law == "exact":
        return partial(exact_transform, kernel, n_steps=config.RICCATI_STEPS, **args)
    function = frozen_memory_transform if law == "frozen" else conditional_mean_transform
    return partial(function, kernel, n_steps=n_steps, **args)


def window_rows(full: bool) -> list[dict]:
    """P(V <= a_n) for X_T^n, both CIR schemes and both Euler schemes at the CIR step counts."""
    rows = []
    n_paths = config.E4_PATHS_FULL if full else config.E4_PATHS_RUN
    for alpha in config.ALPHAS:
        for variant, (x0, lam) in VARIANTS.items():
            for c_n in config.E4_C_VALUES:
                start = time.time()
                kernel = kernel_for(alpha, c_n)
                reference = {name: window_probability(law_transform("exact", kernel, x0, lam), a)
                             for name, _, a in widths(c_n)}
                for scheme in ("frozen", "conditional"):
                    prescribed, n_steps = scheme_steps(scheme, alpha, c_n, full)
                    transform = law_transform(scheme, kernel, x0, lam, n_steps)
                    euler_steps = min(n_steps, config.E4_EULER_MAX_STEPS)
                    coef = euler_coefficients(kernel, euler_steps, config.HORIZON, config.B_DRIFT, x0, lam, config.NU)
                    euler = {label: simulate_paths(coef, n_paths, config.SEED + 41, positive,
                                                   n_chunks=config.N_CHUNKS)["terminal"]
                             for label, positive in (("signed", False), ("positive", True))}
                    for name, theta, a in widths(c_n):
                        p = window_probability(transform, a)
                        row = {"alpha": alpha, "variant": variant, "C_n": c_n, "window": name, "theta": theta,
                               "a_n": a, "scheme": scheme, "N_prescribed": prescribed, "N": n_steps,
                               "p_reference": reference[name], "p_scheme": p,
                               "difference": p - reference[name],
                               "relative_difference": p / reference[name] - 1, "N_euler": euler_steps}
                        for label, terminal in euler.items():
                            row[f"p_euler_{label}"] = float(np.mean(np.abs(terminal) <= a))
                        rows.append(row)
                print(f"windows alpha={alpha} {variant} C={c_n}: {time.time() - start:.1f}s", flush=True)
    return rows


def sampling_checks() -> tuple[list[dict], list[dict]]:
    """Sampled schemes against their transforms, and the sub-step study of scheme (46)-(47)."""
    rows, substep_rows = [], []
    alpha = config.E4_CHECK_ALPHA
    for variant, (x0, lam) in VARIANTS.items():
        for c_n in config.E4_CHECK_C:
            kernel = kernel_for(alpha, c_n)
            args = (config.HORIZON, config.B_DRIFT, x0, lam, config.NU)
            a = math.exp(-config.E4_THETAS[0] * c_n)
            for scheme in ("frozen", "conditional"):
                n_steps = scheme_steps(scheme, alpha, c_n, False)[1]
                if scheme == "frozen":
                    terminal = simulate_frozen_memory(kernel, n_steps, *args, config.E4_CHECK_PATHS,
                                                      config.SEED + 42, n_chunks=config.N_CHUNKS)["terminal"]
                else:
                    terminal = simulate_conditional_mean(kernel, n_steps, *args, config.E4_SUBSTEPS,
                                                         config.E4_CHECK_PATHS, config.SEED + 43,
                                                         n_chunks=config.N_CHUNKS)
                transform = law_transform(scheme, kernel, x0, lam, n_steps)
                p = window_probability(transform, a)
                se = math.sqrt(p * (1 - p) / config.E4_CHECK_PATHS)
                rows.append({"alpha": alpha, "variant": variant, "C_n": c_n, "scheme": scheme, "N": n_steps,
                             "a_n": a, "p_inversion": p, "p_sampled": float(np.mean(terminal <= a)),
                             "difference_in_se": float((np.mean(terminal <= a) - p) / se),
                             "laplace_q1_transform": float(transform(np.array([1.0]))[0].real),
                             "laplace_q1_sampled": float(np.mean(np.exp(-terminal)))})
            n_steps = scheme_steps("conditional", alpha, c_n, False)[1]
            q = np.array([1.0, math.exp(config.E4_THETAS[0] * c_n)])
            ideal = law_transform("conditional", kernel, x0, lam, n_steps)(q).real
            for substeps in config.E4_SUBSTEP_STUDY:
                terminal = simulate_conditional_mean(kernel, n_steps, *args, substeps, config.E4_CHECK_PATHS,
                                                     config.SEED + 43, n_chunks=config.N_CHUNKS)
                for value, target in zip(q, ideal):
                    sample = np.exp(-value * terminal)
                    substep_rows.append({"alpha": alpha, "variant": variant, "C_n": c_n, "N": n_steps,
                                         "substeps": substeps, "q": value, "ideal_transform": target,
                                         "sampled": float(sample.mean()),
                                         "se": float(sample.std() / math.sqrt(sample.size)),
                                         "difference": float(sample.mean() - target)})
    return rows, substep_rows


def repair_rows(full: bool) -> list[dict]:
    """Terminal repair by one CIR transition (Theorem 6.6, Corollary 6.10).

    The input pair is (Yhat_{T-h}, I = A_{N-1}/C_n) of the frozen-memory scheme.
    The exact finite-n transform of the repaired value has coefficients
    Q_n S_n q/(1+S_n q) and 2 log(1+S_n q)/(nu^2 C_n); Theorem 6.6 replaces
    them by Q_n and 2 theta/nu^2 when log S_n = o(C_n).  The deterministic-input
    variant replaces I by its mean.
    """
    rows = []
    for alpha in config.ALPHAS:
        for variant, (x0, lam) in VARIANTS.items():
            for c_n in config.E4_C_VALUES:
                kernel = kernel_for(alpha, c_n)
                n_steps = scheme_steps("frozen", alpha, c_n, full)[1]
                tau = config.HORIZON / n_steps
                a = kernel.d_n + lam * c_n
                s_n = (config.NU * c_n) ** 2 * -math.expm1(-a * tau) / (2 * a)
                q_n = math.exp(-a * tau) / s_n
                joint = partial(frozen_memory_transform, kernel, n_steps=n_steps, horizon=config.HORIZON,
                                b=config.B_DRIFT, x0=x0, lam=lam, nu=config.NU, at_previous=True)
                scheme = law_transform("frozen", kernel, x0, lam, n_steps)
                small = 1e-6
                mean_input = float((1 - joint(np.array([0.0]), u=small)[0].real) / small)

                def coefficients(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                    return q_n * s_n * q / (1 + s_n * q), 2 * np.log1p(s_n * q) / (config.NU**2 * c_n)

                def deterministic(q: np.ndarray) -> np.ndarray:
                    q_coef, u_coef = coefficients(q)
                    return joint(q_coef, u=0.0) * np.exp(-u_coef * mean_input)

                for theta in config.E4_THETAS:
                    a_n = math.exp(-theta * c_n)
                    q_coef, u_coef = coefficients(np.array([1.0 / a_n]))
                    reference = window_probability(law_transform("exact", kernel, x0, lam), a_n)
                    repaired = window_probability(scheme, a_n)
                    fixed_input = window_probability(deterministic, a_n)
                    identity = joint(q_coef, u=float(u_coef[0].real))[0] - scheme(np.array([1.0 / a_n]))[0]
                    limit_u = 2 * theta / config.NU**2
                    rows.append({
                        "alpha": alpha, "variant": variant, "C_n": c_n, "N": n_steps, "theta": theta,
                        "log_S_over_C": math.log(s_n) / c_n, "mean_input": mean_input,
                        "p_reference": reference, "p_repaired": repaired, "p_deterministic_input": fixed_input,
                        "repaired_relative_difference": repaired / reference - 1,
                        "deterministic_relative_difference": fixed_input / reference - 1,
                        "identity_error": float(abs(identity)),
                        "u_finite": float(u_coef[0].real), "u_limit": limit_u,
                        "joint_at_limit_coefficients": float(joint(np.array([q_n]), u=limit_u)[0].real),
                        "joint_mass_at_Q_n": float(joint(np.array([q_n]), u=0.0)[0].real),
                    })
    return rows


def residual_rows(full: bool) -> list[dict]:
    """Both sides of the residual bounds (44) and (45), with the fitted constants K."""
    rows = []
    paths = config.E4_RESIDUAL_PATHS * (10 if full else 1)
    for alpha in config.ALPHAS:
        for variant, (x0, lam) in VARIANTS.items():
            for c_n in config.E4_RESIDUAL_C:
                kernel = kernel_for(alpha, c_n)
                for scheme in ("frozen", "conditional"):
                    n_steps = min(scheme_steps(scheme, alpha, c_n, full)[1], config.E4_RESIDUAL_MAX_STEPS)
                    q = np.concatenate([[0.0], np.geomspace(1e-2, math.exp(config.E4_M_STAR * c_n),
                                                            config.E4_Q_POINTS - 1)])
                    exact = law_transform("exact", kernel, x0, lam)(q).real
                    approx = law_transform(scheme, kernel, x0, lam, n_steps)(q).real
                    coupled = coupled_residual(kernel, scheme, n_steps, config.E4_RESIDUAL_SUBSTEPS,
                                               config.HORIZON, config.B_DRIFT, x0, lam, config.NU, paths,
                                               config.SEED + 44, n_chunks=config.N_CHUNKS)
                    residual = float(coupled["abs_residual"].max()) / c_n
                    laplace = float(np.max(np.abs(approx - exact)))
                    path_error = float(coupled["abs_error"].max())
                    rows.append({"alpha": alpha, "variant": variant, "C_n": c_n, "scheme": scheme, "N": n_steps,
                                 "q_max": float(q.max()), "sup_laplace_error": laplace,
                                 "sup_path_error": path_error, "sup_residual_over_C": residual,
                                 "K_laplace": laplace / residual, "K_path": path_error / residual})
    return rows


def plot(rows: list[dict]) -> None:
    """Window probability of each law against C_n (basic model)."""
    for theta in config.E4_THETAS:
        fig, axes = new_figure(len(config.ALPHAS), 5.5)
        for ax, alpha in zip(axes, config.ALPHAS):
            sub = [r for r in rows if r["alpha"] == alpha and r["variant"] == "basic" and r["theta"] == theta]
            frozen = [r for r in sub if r["scheme"] == "frozen"]
            conditional = [r for r in sub if r["scheme"] == "conditional"]
            c = [r["C_n"] for r in frozen]
            ax.plot(c, [r["p_reference"] for r in frozen], "k-o", label="X_T^n (exact)")
            ax.plot(c, [r["p_scheme"] for r in frozen], "s--", label="frozen memory")
            ax.plot(c, [r["p_scheme"] for r in conditional], "^:", label="conditional mean")
            ax.plot(c, [r["p_euler_signed"] for r in frozen], "v-", label="signed Euler")
            ax.plot(c, [r["p_euler_positive"] for r in frozen], "d-", label="positive-part Euler")
            ax.set(title=f"alpha={alpha}, theta={theta:g}", xlabel="C_n", ylabel="P(V <= exp(-theta C_n))")
            ax.legend(fontsize=7)
        save_figure(fig, f"exp4_window_theta{theta:g}".replace(".", "p"))


def main() -> None:
    """Run the experiment and write its tables, figures and summary."""
    full = parse_full_flag(__doc__)
    start = time.time()
    windows = window_rows(full)
    write_table("exp4_window_probabilities", windows)
    plot(windows)
    repair = repair_rows(full)
    write_table("exp4_repair_criterion", repair)
    checks, substeps = sampling_checks()
    write_table("exp4_sampling_checks", checks)
    write_table("exp4_substep_study", substeps)
    write_table("exp4_residual_bounds", residual_rows(full))
    write_summary("exp4_summary", {"full": full, "runtime_seconds": time.time() - start})


if __name__ == "__main__":
    main()
