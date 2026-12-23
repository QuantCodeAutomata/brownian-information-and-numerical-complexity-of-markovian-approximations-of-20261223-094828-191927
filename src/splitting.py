"""Splitting stages of Section 6.6 (basic model x_0 = lambda = 0).

The state is (X, P_1, ..., P_{J-1}) with memory coordinates
P_l = int_0^t e^{-rho_l (t-s)} X_s ds.  The drift flow is the linear system
P_l' = X - rho_l P_l, X' = C_n b - d_n X + sum_l omega_l P_l; the diffusion
stage dX = nu C_n sqrt(X) dB leaves P unchanged.
"""

import numpy as np
from numba import njit, prange
from scipy.linalg import expm
from scipy.special import gammainc
from scipy.stats import poisson

from src.cir import cir_step
from src.kernel import Kernel
from src.schemes import chunk_bounds


def drift_flow(kernel: Kernel, tau: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact drift flow over time tau as the affine map s -> M s + g."""
    if tau <= 0:
        raise ValueError("tau must be positive")
    size = kernel.omega.size + 1
    augmented = np.zeros((size + 1, size + 1))
    augmented[0, 0] = -kernel.d_n
    augmented[0, 1:size] = kernel.omega
    augmented[1:size, 0] = 1.0
    augmented[np.arange(1, size), np.arange(1, size)] = -kernel.rho
    augmented[0, size] = kernel.c_n * b
    flow = expm(tau * augmented)
    return flow[:size, :size], flow[:size, size]


def drift_lower_bound(kernel: Kernel, tau: float, b: float) -> float:
    """(C_n b / d_n)(1 - e^{-d_n tau}) of Theorem 6.12 part 1."""
    return float(kernel.c_n * b / kernel.d_n * -np.expm1(-kernel.d_n * tau))


def pure_diffusion_sample(x: float, c_n: float, nu: float, tau: float, size: int,
                          rng: np.random.Generator) -> np.ndarray:
    """Exact endpoints of dV = nu C_n sqrt(V) dB over tau from V = x >= 0."""
    if x < 0 or tau <= 0:
        raise ValueError("x must be non-negative and tau positive")
    s = (nu * c_n) ** 2 * tau / 2.0
    n = rng.poisson(x / s, size)
    return np.where(n > 0, s * rng.standard_gamma(np.maximum(n, 1)), 0.0)


def pure_diffusion_window(x: float, a: float, c_n: float, nu: float, tau: float) -> float:
    """P(V <= a) - P(V = 0) for the pure-diffusion transition from x, by its series."""
    if x < 0 or a < 0 or tau <= 0:
        raise ValueError("x and a must be non-negative and tau positive")
    s = (nu * c_n) ** 2 * tau / 2.0
    mean = x / s
    half_width = 12.0 * np.sqrt(mean) + 30.0
    n = np.arange(max(1, int(mean - half_width)), int(mean + half_width) + 1)
    return float(np.sum(poisson.pmf(n, mean) * gammainc(n, a / s)))


@njit(cache=True, parallel=True)
def _strang_kernel(matrix, offset, n_steps, sig2, h, bounds, seed, terminal):
    size = offset.size
    for c in prange(bounds.size - 1):
        np.random.seed(seed + c)
        state = np.empty(size)
        new = np.empty(size)
        for i in range(bounds[c], bounds[c + 1]):
            state[:] = 0.0
            for j in range(n_steps):
                for half in range(2):
                    for r in range(size):
                        acc = offset[r]
                        for m in range(size):
                            acc += matrix[r, m] * state[m]
                        new[r] = acc
                    state[:] = new
                    if half == 0:
                        state[0] = cir_step(max(state[0], 0.0), 0.0, 0.0, sig2, h)
            terminal[i] = state[0]


def simulate_strang(kernel: Kernel, n_steps: int, horizon: float, b: float, nu: float, n_paths: int,
                    seed: int, n_chunks: int = 64) -> np.ndarray:
    """Terminal values of the drift-diffusion-drift Strang composition.

    Each step is a drift flow of length h/2, the exact pure-diffusion transition
    over h and a second drift flow of length h/2.
    """
    if n_steps < 1 or n_paths < 1:
        raise ValueError("n_steps and n_paths must be positive")
    h = horizon / n_steps
    matrix, offset = drift_flow(kernel, h / 2.0, b)
    terminal = np.empty(n_paths)
    _strang_kernel(np.ascontiguousarray(matrix), offset, n_steps, (nu * kernel.c_n) ** 2, h,
                   chunk_bounds(n_paths, n_chunks), seed, terminal)
    return terminal


def shinozaki_first_sc_state(kernel: Kernel, h: float, b: float, nu: float) -> float:
    """(C_n h / 2)(b - nu^2 C_n / 4): aggregate state after the first SC half-step (Section 6.6)."""
    return kernel.c_n * h / 2.0 * (b - nu**2 * kernel.c_n / 4.0)
