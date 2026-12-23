"""Positive exponential-sum kernels k_n, their first-kind resolvents and memory kernels.

Notation follows Section 2 and Lemma 4.1 of the paper: k_n(t) = sum_j w_j exp(-lambda_j t),
C_n = k_n(0), L_n = C_n^{-1} delta_0 + l_n(t) dt, d_n = C_n l_n(0) and
m_n = -C_n l_n' = sum_l omega_l exp(-rho_l t).
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import gamma


@dataclass(frozen=True)
class Kernel:
    """Finite-factor kernel and its resolvent data.

    Attributes
    ----------
    alpha : singularity exponent of the limit kernel t^{-alpha}.
    c_n : C_n = k_n(0).
    lam, w : rates and positive weights of k_n.
    rho, omega : rates and positive weights of the memory kernel m_n.
    d_n : sum_j w_j lambda_j / C_n.
    khat0 : Laplace transform of k_n at zero, sum_j w_j / lambda_j.
    """

    alpha: float
    c_n: float
    lam: np.ndarray
    w: np.ndarray
    rho: np.ndarray
    omega: np.ndarray
    d_n: float
    khat0: float

    @property
    def n_factors(self) -> int:
        """Number J_n of exponential factors."""
        return int(self.lam.size)

    @property
    def eta_n(self) -> float:
        """Kernel resolution scale eta_n = C_n^{-1/alpha}."""
        return float(self.c_n ** (-1.0 / self.alpha))


def quadrature_nodes(alpha: float, c_n: float, delta: float, lambda_min: float) -> tuple[np.ndarray, np.ndarray]:
    """Rates and weights of the geometric midpoint quadrature of t^{-alpha}.

    t^{-alpha} = Gamma(alpha)^{-1} int_0^inf u^{alpha-1} exp(-ut) du, with rates
    lambda_j = lambda_min exp((j-1) delta) and weights equal to the measure of the
    cell [lambda_j e^{-delta/2}, lambda_j e^{delta/2}].  Nodes are added until the
    total weight reaches ``c_n``; the last weight is reduced so that sum_j w_j = c_n.
    """
    if not 0.0 < alpha < 0.5:
        raise ValueError("alpha must lie in (0, 1/2)")
    if c_n <= 0 or delta <= 0 or lambda_min <= 0:
        raise ValueError("c_n, delta and lambda_min must be positive")
    cell_factor = (np.exp(alpha * delta / 2) - np.exp(-alpha * delta / 2)) / (alpha * gamma(alpha))
    rates: list[float] = []
    weights: list[float] = []
    total = 0.0
    while c_n - total > 1e-12 * c_n:
        rate = lambda_min * np.exp(len(rates) * delta)
        rates.append(rate)
        weights.append(min(cell_factor * rate**alpha, c_n - total))
        total += weights[-1]
    return np.array(rates), np.array(weights)


def laplace_kernel(z: float, lam: np.ndarray, w: np.ndarray) -> float:
    """khat_n(z) = sum_j w_j / (z + lambda_j)."""
    return float(np.sum(w / (z + lam)))


def resolvent_data(lam: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interlacing rates rho_l and weights omega_l of m_n (Lemma 4.1).

    rho_l in (lambda_l, lambda_{l+1}) solves khat_n(-rho) = 0 and
    omega_l = -C_n / khat_n'(-rho_l).
    """
    c_n = float(np.sum(w))
    rho = np.empty(lam.size - 1)
    for i in range(lam.size - 1):
        gap = lam[i + 1] - lam[i]
        # khat_n(-rho) changes sign between consecutive poles; shrink the
        # bracket offset until both ends have opposite signs.
        offset = 1e-3 * gap
        while laplace_kernel(-(lam[i] + offset), lam, w) * laplace_kernel(-(lam[i + 1] - offset), lam, w) > 0:
            offset *= 1e-2
            if offset < 4 * np.finfo(float).eps * lam[i + 1]:
                raise RuntimeError("root of khat_n is not separated from a pole")
        rho[i] = brentq(lambda r: laplace_kernel(-r, lam, w), lam[i] + offset, lam[i + 1] - offset,
                        xtol=1e-300, rtol=4 * np.finfo(float).eps, maxiter=500)
    omega = c_n / np.sum(w[None, :] / (lam[None, :] - rho[:, None]) ** 2, axis=1)
    return rho, omega


def kernel_from_nodes(alpha: float, lam: np.ndarray, w: np.ndarray) -> Kernel:
    """Assemble a :class:`Kernel` from increasing rates and positive weights."""
    if np.any(w <= 0) or np.any(lam <= 0) or np.any(np.diff(lam) <= 0):
        raise ValueError("weights must be positive and rates positive and increasing")
    rho, omega = resolvent_data(lam, w)
    c_n = float(np.sum(w))
    return Kernel(alpha=alpha, c_n=c_n, lam=lam, w=w, rho=rho, omega=omega,
                  d_n=float(np.sum(w * lam) / c_n), khat0=float(np.sum(w / lam)))


def build_kernel(alpha: float, c_n: float, delta: float, lambda_min: float) -> Kernel:
    """Kernel with C_n = ``c_n`` from the geometric midpoint quadrature."""
    lam, w = quadrature_nodes(alpha, c_n, delta, lambda_min)
    return kernel_from_nodes(alpha, lam, w)


def kernel_value(kernel: Kernel, t: np.ndarray) -> np.ndarray:
    """k_n(t)."""
    return np.exp(-np.multiply.outer(np.asarray(t, dtype=float), kernel.lam)) @ kernel.w


def memory_value(kernel: Kernel, t: np.ndarray) -> np.ndarray:
    """m_n(t) = sum_l omega_l exp(-rho_l t)."""
    return np.exp(-np.multiply.outer(np.asarray(t, dtype=float), kernel.rho)) @ kernel.omega


def ell_value(kernel: Kernel, t: np.ndarray) -> np.ndarray:
    """Resolvent density l_n(t) = 1/khat_n(0) + sum_l omega_l exp(-rho_l t) / (C_n rho_l)."""
    decay = np.exp(-np.multiply.outer(np.asarray(t, dtype=float), kernel.rho))
    return 1.0 / kernel.khat0 + decay @ (kernel.omega / kernel.rho) / kernel.c_n


def frozen_bridge_variance(kernel: Kernel, n_cells: int, b: float, horizon: float, nu: float) -> float:
    """Bridge variance of X_T^n given the grid values with the diffusion coefficient frozen.

    Basic model (x_0 = lambda = 0): nu^2 sum_cells E[X] int_cell (k_n(T-s) - cell mean)^2 ds, with
    E[X_s] = b int_0^s k_n taken at the cell midpoint. It is the part of E Var(X_T^n | G_N) due to
    the variation of the kernel inside the cells, without the error of sqrt(X) itself.
    """
    lam, w, h = kernel.lam, kernel.w, horizon / n_cells
    lower = horizon - h * np.arange(1, n_cells + 1)
    midpoint = h * (np.arange(n_cells) + 0.5)
    mean_x = b * -np.expm1(-np.outer(midpoint, lam)) @ (w / lam)
    first = (np.exp(-np.outer(lower, lam)) * -np.expm1(-lam * h)) @ (w / lam)
    rates = lam[:, None] + lam[None, :]
    pair = np.outer(w, w) * -np.expm1(-rates * h) / rates
    decay = np.exp(-np.outer(lower, lam))
    square = np.einsum("ci,ij,cj->c", decay, pair, decay)
    return float(nu**2 * np.sum(mean_x * (square - first**2 / h)))


def limit_resolvent_density(alpha: float, t: float) -> float:
    """L(t) = t^{alpha-1} / (Gamma(alpha) Gamma(1-alpha))."""
    return float(t ** (alpha - 1.0) / (gamma(alpha) * gamma(1.0 - alpha)))


def boundary_constant(alpha: float, b: float, x0: float, horizon: float, nu: float) -> tuple[float, float]:
    """b_partial(T) = b + x0 L(T) and gamma_T = 2 b_partial(T) / nu^2."""
    b_partial = b + x0 * limit_resolvent_density(alpha, horizon)
    return b_partial, 2.0 * b_partial / nu**2


def admissibility_report(kernel: Kernel, horizon: float, n_points: int = 4000) -> dict[str, float]:
    """Finite-n diagnostics of the kernel conditions (1) on a logarithmic time grid."""
    t = np.logspace(-10, np.log10(horizon), n_points)
    ratio = kernel_value(kernel, t) * t**kernel.alpha
    resolved = t >= min(kernel.eta_n, horizon)
    return {
        "C_n": kernel.c_n,
        "J_n": kernel.n_factors,
        "d_n": kernel.d_n,
        "eta_n": kernel.eta_n,
        "Lambda_n": float(kernel.lam[-1]),
        "d_n_eta_n": kernel.d_n * kernel.eta_n,
        "Lambda_n_eta_n": float(kernel.lam[-1]) * kernel.eta_n,
        "max_k_over_limit": float(ratio.max()),
        "min_k_over_limit_on_eta_T": float(ratio[resolved].min()) if resolved.any() else float("nan"),
        "k_over_limit_at_T": float(ratio[-1]),
    }
