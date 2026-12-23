"""Euler schemes (31) of the regularised Volterra square-root process.

Over the cell [t_j, t_j + h] the drift C(b + x0 l_n(t)) - a Y_j + (m_n * Y_pi)(t)
is integrated exactly.  With memory coordinates P_l(t) = int_0^t e^{-rho_l (t-s)}
Y_pi(s) ds and phi_l = (1 - e^{-rho_l h}) / rho_l,

    Y_{j+1} = Y_j + det_j + (-a h + kappa_h) Y_j + sum_l omega_l phi_l P_l
              + nu C_n sigma0(Y_j) dB_j,
    P_l <- e^{-rho_l h} P_l + phi_l Y_j,

where kappa_h = sum_l omega_l (h - phi_l)/rho_l is the weight w_0^(h) of eq (32).
"""

from typing import NamedTuple

import numpy as np
from scipy.special import gamma, hyp1f1
from numba import njit, prange

from data.generate_synthetic import brownian_increment, brownian_increments
from src.kernel import Kernel


class EulerCoefficients(NamedTuple):
    """Precomputed per-step coefficients of scheme (31) on a uniform mesh."""

    h: float
    det: np.ndarray  # exact integral of C(b + x0 l_n) over each cell, length N
    lin: float  # coefficient of Y_j: -a h + kappa_h
    gain: np.ndarray  # omega_l phi_l
    decay: np.ndarray  # e^{-rho_l h}
    phi: np.ndarray  # (1 - e^{-rho_l h}) / rho_l
    diff: float  # nu C_n
    x0: float
    damping: float  # a h with a = d_n + lambda C_n

    @property
    def n_steps(self) -> int:
        """Number N of cells."""
        return int(self.det.size)


def _cell_weight(rho: np.ndarray, h: float) -> np.ndarray:
    """(h - phi_l) / rho_l, with a series expansion for small rho h."""
    x = rho * h
    phi = -np.expm1(-x) / rho
    exact = (h - phi) / rho
    series = h**2 * (0.5 - x / 6.0 + x**2 / 24.0)
    return np.where(x < 1e-3, series, exact)


def euler_coefficients(kernel: Kernel, n_steps: int, horizon: float, b: float, x0: float,
                       lam: float, nu: float) -> EulerCoefficients:
    """Coefficients of scheme (31) with N = ``n_steps`` cells on [0, T]."""
    if n_steps < 1 or horizon <= 0 or nu <= 0 or b < 0 or x0 < 0 or lam < 0:
        raise ValueError("invalid scheme parameters")
    h = horizon / n_steps
    rho, omega, c_n = kernel.rho, kernel.omega, kernel.c_n
    phi = -np.expm1(-rho * h) / rho
    a = kernel.d_n + lam * c_n
    det = np.full(n_steps, c_n * b * h)
    if x0 > 0:
        starts = h * np.arange(n_steps)
        amplitude = omega / rho * phi  # int_cell e^{-rho s} ds / rho, times omega
        det += x0 * c_n * h / kernel.khat0
        for block in range(0, n_steps, 4096):
            det[block:block + 4096] += x0 * np.exp(-np.outer(starts[block:block + 4096], rho)) @ amplitude
    kappa_h = float(np.sum(omega * _cell_weight(rho, h)))
    return EulerCoefficients(h=h, det=det, lin=-a * h + kappa_h, gain=omega * phi,
                             decay=np.exp(-rho * h), phi=phi, diff=nu * c_n, x0=x0, damping=a * h)


@njit(cache=True, fastmath=True, inline="always")
def sigma0(y: float, positive: bool) -> float:
    """sqrt(y_+) for the positive-part scheme, sqrt|y| for the signed scheme."""
    if positive:
        return np.sqrt(max(y, 0.0))
    return np.sqrt(abs(y))


@njit(cache=True, fastmath=True, inline="always")
def euler_step(y: float, p: np.ndarray, det_j: float, lin: float, gain: np.ndarray,
               decay: np.ndarray, phi: np.ndarray, noise: float) -> float:
    """One step of scheme (31); updates the memory coordinates ``p`` in place."""
    mem = 0.0
    for l in range(p.size):
        mem += gain[l] * p[l]
        p[l] = decay[l] * p[l] + phi[l] * y
    return y + det_j + lin * y + mem + noise


@njit(cache=True, fastmath=True, inline="always")
def implicit_sqrt_step(y: float, p: np.ndarray, det_j: float, lin: float, gain: np.ndarray,
                       decay: np.ndarray, phi: np.ndarray, damping: float, diff: float,
                       h: float, db: float) -> float:
    """Drift-implicit step for sqrt(Y) with the cell input and memory of scheme (31).

    Alfonsi's scheme; nonnegative whenever the cell input is at least nu^2 C_n^2 h / 4,
    which holds for the basic model if nu^2 C_n <= 4 b.
    """
    cell_input = det_j + (lin + damping) * y
    for l in range(p.size):
        cell_input += gain[l] * p[l]
        p[l] = decay[l] * p[l] + phi[l] * y
    z = np.sqrt(y) + 0.5 * diff * db
    lead = 1.0 + 0.5 * damping
    root = (z + np.sqrt(z * z + 2.0 * lead * (cell_input - 0.25 * diff * diff * h))) / (2.0 * lead)
    return root * root


def chunk_bounds(n_paths: int, n_chunks: int) -> np.ndarray:
    """Split ``n_paths`` paths into ``n_chunks`` contiguous blocks."""
    if n_paths < 1 or n_chunks < 1:
        raise ValueError("n_paths and n_chunks must be positive")
    return np.linspace(0, n_paths, min(n_chunks, n_paths) + 1).astype(np.int64)


@njit(cache=True, fastmath=True, parallel=True)
def _paths_kernel(det, lin, gain, decay, phi, diff, x0, h, positive, bounds, seed,
                  terminal, previous, minimum, neg_memory, weight):
    n_steps = det.size
    for c in prange(bounds.size - 1):
        np.random.seed(seed + c)
        p = np.empty(gain.size)
        sq = np.sqrt(h)
        for i in range(bounds[c], bounds[c + 1]):
            p[:] = 0.0
            y = x0
            y_prev = x0
            y_min = x0
            neg_max = 0.0
            for j in range(n_steps):
                noise = diff * sigma0(y, positive) * brownian_increment(sq)
                y_prev = y
                y = euler_step(y, p, det[j], lin, gain, decay, phi, noise)
                y_min = min(y_min, y)
                if weight.size > 0:
                    neg = 0.0
                    for l in range(p.size):
                        neg += max(-p[l] * weight[l], 0.0)
                    neg_max = max(neg_max, neg)
            terminal[i] = y
            previous[i] = y_prev
            minimum[i] = y_min
            neg_memory[i] = neg_max


def simulate_paths(coef: EulerCoefficients, n_paths: int, seed: int, positive: bool,
                   n_chunks: int = 64, memory_weight: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Simulate scheme (31).

    Returns ``terminal`` (Y_N), ``previous`` (Y_{N-1}), ``minimum`` (min_j Y_j) and
    ``neg_memory`` (max_j sum_l (U_l)^- with U_l = weight_l P_l, zero without weights).
    """
    out = {k: np.empty(n_paths) for k in ("terminal", "previous", "minimum", "neg_memory")}
    weight = np.empty(0) if memory_weight is None else np.asarray(memory_weight, dtype=float)
    _paths_kernel(coef.det, coef.lin, coef.gain, coef.decay, coef.phi, coef.diff, coef.x0, coef.h,
                  positive, chunk_bounds(n_paths, n_chunks), seed, out["terminal"], out["previous"],
                  out["minimum"], out["neg_memory"], weight)
    return out


@njit(cache=True, fastmath=True, parallel=True)
def _moments_kernel(det, lin, gain, decay, phi, diff, x0, h, positive, bounds, seed, orders,
                    neg_orders, r_h, mom, inc, neg, sig):
    n_steps = det.size
    for c in prange(bounds.size - 1):
        np.random.seed(seed + c)
        p = np.empty(gain.size)
        sq = np.sqrt(h)
        for i in range(bounds[c], bounds[c + 1]):
            p[:] = 0.0
            y = x0
            for j in range(n_steps):
                noise = diff * sigma0(y, positive) * brownian_increment(sq)
                y_new = euler_step(y, p, det[j], lin, gain, decay, phi, noise)
                for k in range(orders.size):
                    mom[c, k, j] += abs(y_new) ** orders[k]
                    inc[c, k, j] += abs(y_new - y) ** orders[k]
                for k in range(neg_orders.size):
                    neg[c, k, j] += (r_h / abs(y_new)) ** neg_orders[k]
                ds = sigma0(y_new, positive) - sigma0(y, positive)
                sig[c, j] += ds * ds
                y = y_new


def simulate_moments(coef: EulerCoefficients, n_paths: int, seed: int, positive: bool,
                     orders: tuple[float, ...], neg_orders: tuple[float, ...] = (),
                     r_h: float = 1.0, n_chunks: int = 64) -> dict[str, np.ndarray]:
    """Per-step Monte Carlo moments of scheme (31).

    Returns arrays indexed by block c and grid index j = 1..N (position j-1):
    ``moment[c,k,j]`` = E|Y_j|^p, ``increment[c,k,j]`` = E|Y_j - Y_{j-1}|^p,
    ``negative[c,k,j]`` = E (r_h/|Y_j|)^p and ``sigma_increment[c,j]``
    = E|sigma0(Y_j) - sigma0(Y_{j-1})|^2, plus ``block_size``.
    """
    bounds = chunk_bounds(n_paths, n_chunks)
    n_blocks, n_steps = bounds.size - 1, coef.n_steps
    orders_a = np.asarray(orders, dtype=float)
    neg_a = np.asarray(neg_orders, dtype=float)
    mom = np.zeros((n_blocks, orders_a.size, n_steps))
    inc = np.zeros_like(mom)
    neg = np.zeros((n_blocks, neg_a.size, n_steps))
    sig = np.zeros((n_blocks, n_steps))
    _moments_kernel(coef.det, coef.lin, coef.gain, coef.decay, coef.phi, coef.diff, coef.x0, coef.h,
                    positive, bounds, seed, orders_a, neg_a, r_h, mom, inc, neg, sig)
    size = np.diff(bounds).astype(float)
    return {
        "moment": mom / size[:, None, None],
        "increment": inc / size[:, None, None],
        "negative": neg / size[:, None, None],
        "sigma_increment": sig / size[:, None],
        "block_size": size,
    }


def gaussian_negative_moment(mu: np.ndarray, p: float) -> np.ndarray:
    """E |mu + Z|^{-p}, 0 < p < 1, Z standard normal (Kummer representation)."""
    if not 0 < p < 1:
        raise ValueError("p must lie in (0, 1)")
    x = 0.5 * np.asarray(mu, dtype=float) ** 2
    a = p / 2.0
    out = np.empty_like(x)
    near = x < 50.0
    k_p = 2.0 ** (-a) * gamma((1.0 - p) / 2.0) / np.sqrt(np.pi)
    out[near] = k_p * hyp1f1(a, 0.5, -x[near])
    far = x[~near]
    out[~near] = np.abs(mu[~near]) ** (-p) * (1.0 + a * (a + 0.5) / far)
    return out


def conditional_negative_moments(coef: EulerCoefficients, n_paths: int, seed: int, p_values: tuple[float, ...],
                                 r_h: float, indices: tuple[int, ...]) -> dict[int, np.ndarray]:
    """E (r_h/|Y_j|)^p of the signed scheme with the last Gaussian integrated out exactly.

    For each j >= 2 in ``indices`` returns an array (len(p_values), n_paths) of
    E[(r_h/|Y_j|)^p | F_{j-1}], whose variance is finite for every p < 1.
    """
    if min(indices) < 2 or max(indices) > coef.n_steps:
        raise ValueError("indices must lie in [2, N]")
    rng = np.random.default_rng(seed)
    y = np.full(n_paths, coef.x0)
    memory = np.zeros((n_paths, coef.gain.size))
    out = {}
    for j in range(max(indices)):
        mean = y + coef.det[j] + coef.lin * y + memory @ coef.gain
        scale = coef.diff * np.sqrt(np.abs(y) * coef.h)
        if j + 1 in indices:
            out[j + 1] = np.stack([(r_h / scale) ** p * gaussian_negative_moment(mean / scale, p)
                                   for p in p_values])
        memory = memory * coef.decay + np.outer(y, coef.phi)
        y = mean + scale * brownian_increments(rng, n_paths, 1.0)
    return out


def response_kernel(kernel: Kernel, n_steps: int, horizon: float) -> np.ndarray:
    """G_j^0 of Lemma 5.1, j = 0..N: the noiseless, input-free recursion with a = d_n."""
    coef = euler_coefficients(kernel, n_steps, horizon, 0.0, 0.0, 0.0, 1.0)
    g = np.empty(n_steps + 1)
    g[0] = 1.0
    p = np.zeros(kernel.rho.size)
    for j in range(n_steps):
        g[j + 1] = euler_step(g[j], p, 0.0, coef.lin, coef.gain, coef.decay, coef.phi, 0.0)
    return g
