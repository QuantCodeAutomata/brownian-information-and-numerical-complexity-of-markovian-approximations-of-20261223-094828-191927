"""Exact Laplace transforms and Laplace inversion.

The regularised process X^n and both CIR schemes of Section 6 are affine, so
E exp(-q V - u I) is computed without sampling:

* ``exact_transform``          -- X_T^n, backward Riccati system of Theorem 6.4;
* ``frozen_memory_transform``  -- scheme (43), backward substitution;
* ``conditional_mean_transform`` -- ideal transitions of scheme (46)-(47).

With the symmetrised memory variables y_l = sqrt(omega_l) z_l / C_n the linear
part of these systems has the symmetric matrix
S = [[-a, sqrt(omega)^T], [sqrt(omega), -diag(rho)]].
"""

from typing import Callable

import numpy as np
from numba import njit, prange
from scipy.special import comb

from src.kernel import Kernel


def _check_model(horizon: float, b: float, x0: float, lam: float, nu: float) -> None:
    if horizon <= 0 or b < 0 or x0 < 0 or lam < 0 or nu <= 0:
        raise ValueError("invalid model parameters")


def linear_modes(kernel: Kernel, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Eigen-decomposition (values, vectors) of S with a = d_n + lambda C_n."""
    root = np.sqrt(kernel.omega)
    size = root.size + 1
    s = np.zeros((size, size))
    s[0, 0] = -(kernel.d_n + lam * kernel.c_n)
    s[0, 1:] = root
    s[1:, 0] = root
    s[np.arange(1, size), np.arange(1, size)] = -kernel.rho
    return np.linalg.eigh(s)


def input_function(kernel: Kernel, t: np.ndarray, b: float, x0: float) -> np.ndarray:
    """f(t) = C_n b + C_n x_0 l_n(t)."""
    t = np.asarray(t, dtype=float)
    if x0 == 0:
        return np.full(t.shape, kernel.c_n * b)
    weights = kernel.omega / (kernel.c_n * kernel.rho)
    ell = 1.0 / kernel.khat0 + sum(w * np.exp(-r * t) for w, r in zip(weights, kernel.rho))
    return kernel.c_n * (b + x0 * ell)


@njit(cache=True, fastmath=True, parallel=True)
def _riccati_kernel(q, y0, h, values, vectors, sig2, immigration, out_exp):
    n_modes = values.size
    for i in prange(q.size):
        v = np.zeros(n_modes, dtype=np.complex128)
        w = np.zeros(n_modes, dtype=np.complex128)
        v[0] = q[i]
        for l in range(1, n_modes):
            v[l] = y0[i, l - 1]
        c = 0.0j
        for j in range(h.size):
            half = 0.25 * sig2 * h[j]
            start = v[0]
            c += immigration[j] * (2.0 / sig2) * np.log(1.0 + half * start)
            v[0] = start / (1.0 + half * start)
            for k in range(n_modes):
                acc = 0.0j
                for m in range(n_modes):
                    acc += vectors[m, k] * v[m]
                w[k] = acc * np.exp(values[k] * h[j])
            for m in range(n_modes):
                acc = 0.0j
                for k in range(n_modes):
                    acc += vectors[m, k] * w[k]
                v[m] = acc
            end = v[0]
            c += immigration[j] * (2.0 / sig2) * np.log(1.0 + half * end)
            v[0] = end / (1.0 + half * end)
        out_exp[i] = v[0]
        y0[i, 0] = c


def exact_transform(kernel: Kernel, q: np.ndarray, horizon: float, b: float, x0: float, lam: float,
                    nu: float, u: float = 0.0, n_steps: int = 3000, s_min_factor: float = 1e-3) -> np.ndarray:
    """E exp(-q X_T^n - u I_n(T)) for complex q with Re q >= 0 (Theorem 6.4).

    I_n(T) = b + x_0 l_n(T) + sum_l (omega_l / C_n) P_l(T) is the immigration proxy.
    The system is integrated by Strang splitting (exact quadratic and linear
    flows) on a mesh graded towards the initial layer of width 2/(nu^2 C_n^2 |q|).
    """
    _check_model(horizon, b, x0, lam, nu)
    q = np.atleast_1d(np.asarray(q, dtype=np.complex128))
    if np.any(q.real < 0):
        raise ValueError("Re q must be non-negative")
    values, vectors = linear_modes(kernel, lam)
    sig2 = (nu * kernel.c_n) ** 2
    q_max = max(float(np.max(np.abs(q))), 1.0)
    s_min = min(s_min_factor * 2.0 / (sig2 * q_max), horizon / n_steps)
    grid = np.concatenate([[0.0], np.geomspace(s_min, horizon, n_steps)])
    # cap the step so that the smooth part stays resolved
    grid = np.unique(np.concatenate([grid, np.linspace(0.0, horizon, n_steps // 2 + 1)]))
    h = np.diff(grid)
    mid = 0.5 * (grid[1:] + grid[:-1])
    immigration = input_function(kernel, horizon - mid, b, x0).astype(np.float64)
    root = np.sqrt(kernel.omega)
    y = np.tile(u * root / kernel.c_n, (q.size, 1)).astype(np.complex128)
    p_end = np.empty(q.size, dtype=np.complex128)
    _riccati_kernel(q, y, h, values, vectors, sig2, immigration, p_end)
    c_total = y[:, 0] + u * input_function(kernel, np.array(horizon), b, x0) / kernel.c_n
    return np.exp(-p_end * x0 - c_total)


@njit(cache=True, fastmath=True, parallel=True)
def _frozen_kernel(q, u, immigration, decay, phi, omega, shrink, tau_a, sig2, c_n, start_alpha, out, x0):
    n_factors = omega.size
    n_steps = immigration.size
    for i in prange(q.size):
        alpha = q[i]
        beta = np.zeros(n_factors, dtype=np.complex128)
        c = 0.0j
        last = n_steps
        if start_alpha:
            # weighted state at s_n = T - h: exp(-q Y_{N-1} - u I), I = A_{N-1}/C_n
            last = n_steps - 1
            for l in range(n_factors):
                beta[l] = u * omega[l] / c_n
            c = u * immigration[n_steps - 1] / c_n
        for j in range(last - 1, -1, -1):
            z = 1.0 + 0.5 * sig2 * tau_a * alpha
            integral = (2.0 / sig2) * np.log(z)
            memory = 0.0j
            for l in range(n_factors):
                memory += beta[l] * phi[l]
                beta[l] = decay[l] * beta[l] + omega[l] * integral
            c += immigration[j] * integral
            alpha = alpha * shrink / z + memory
        out[i] = np.exp(-alpha * x0 - c)


def frozen_memory_transform(kernel: Kernel, q: np.ndarray, n_steps: int, horizon: float, b: float,
                            x0: float, lam: float, nu: float, u: float = 0.0,
                            at_previous: bool = False) -> np.ndarray:
    """E exp(-q Yhat) of the frozen-memory scheme (43) with N = ``n_steps``.

    With ``at_previous`` the transform is E exp(-q Yhat_{T-h} - u A_{N-1}/C_n),
    the input pair of the last transition (Theorem 6.6, Corollary 6.10);
    otherwise it is E exp(-q Yhat_T).
    """
    _check_model(horizon, b, x0, lam, nu)
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    q = np.atleast_1d(np.asarray(q, dtype=np.complex128))
    h = horizon / n_steps
    a = kernel.d_n + lam * kernel.c_n
    rho = kernel.rho
    immigration = input_function(kernel, h * np.arange(n_steps), b, x0).astype(np.float64)
    out = np.empty(q.size, dtype=np.complex128)
    _frozen_kernel(q, u, immigration, np.exp(-rho * h), -np.expm1(-rho * h) / rho, kernel.omega,
                   np.exp(-a * h), -np.expm1(-a * h) / a, (nu * kernel.c_n) ** 2, kernel.c_n,
                   at_previous, out, x0)
    return out


def cell_forcing(kernel: Kernel, taus: np.ndarray, starts: np.ndarray, b: float, x0: float,
                 values: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """int_0^tau e^{Lambda (tau - s)} V^T e_0 f(t_j + s) ds for every start t_j and tau.

    Returns an array of shape (starts, taus, modes).
    """
    taus = np.asarray(taus, dtype=float)
    lam_tau = np.multiply.outer(taus, values)
    constant = kernel.c_n * (b + x0 / kernel.khat0)
    safe = np.where(np.abs(values) < 1e-12, 1.0, values)
    base = np.where(np.abs(values) < 1e-12, taus[:, None], np.expm1(lam_tau) / safe)
    out = np.broadcast_to(base * constant * vectors[0], (starts.size, taus.size, values.size)).copy()
    if x0 > 0:
        rates = values[None, :] + kernel.rho[:, None]  # (factors, modes)
        rates = np.where(np.abs(rates) < 1e-10, 1e-10, rates)
        # int_0^tau e^{lambda (tau-s)} e^{-rho s} ds
        integral = (np.exp(lam_tau)[:, None, :] * -np.expm1(-taus[:, None, None] * rates[None])) / rates[None]
        weights = x0 * kernel.omega / kernel.rho
        for block in range(0, starts.size, 1024):
            amp = np.exp(-np.outer(starts[block:block + 1024], kernel.rho)) * weights
            out[block:block + 1024] += np.einsum("jl,tlm->jtm", amp, integral) * vectors[0]
    return out


@njit(cache=True, fastmath=True, parallel=True)
def _conditional_mean_kernel(q, phi_full, g_full, table, expo, vectors, u_modes, shrink, tau_a, a,
                             sig2, h, nodes, weights, out, x0, n_steps):
    n_modes = expo.size
    n_interp = table.shape[1] - 1
    for i in prange(q.size):
        alpha = q[i]
        alpha_next = q[i]
        beta = np.zeros(n_modes - 1, dtype=np.complex128)
        new_beta = np.empty(n_modes - 1, dtype=np.complex128)
        k_modes = np.empty(n_modes, dtype=np.complex128)
        c = 0.0j
        for j in range(n_steps - 1, -1, -1):
            z = 1.0 + 0.5 * sig2 * tau_a * alpha
            v_end = np.log(z)
            k_modes[:] = 0.0
            row = j if table.shape[0] > 1 else 0
            # int_0^h a_w(q) A(t_j + h - w) dw with v = log(1 + sig2 q (1 - e^{-aw}) / (2a))
            for n in range(nodes.size):
                v = v_end * nodes[n]
                w = -np.log(1.0 - 2.0 * a * (np.exp(v) - 1.0) / (alpha * sig2)) / a
                tau = h - w
                weight = (2.0 / sig2) * weights[n] * v_end
                position = tau / h * n_interp
                index = min(max(int(position.real), 0), n_interp - 1)
                value = table[row, index] + (position - index) * (table[row, index + 1] - table[row, index])
                c += weight * value
                for m in range(n_modes):
                    k_modes[m] += weight * np.exp(expo[m] * tau)
            for m in range(n_modes):
                k_modes[m] *= u_modes[m]
            # A(t_j + tau) depends on the state (Z_j, y_j) through V e^{Lambda tau} V^T
            for r in range(n_modes):
                acc = 0.0j
                for m in range(n_modes):
                    acc += vectors[r, m] * k_modes[m]
                for l in range(1, n_modes):
                    acc += phi_full[l, r] * beta[l - 1]
                if r == 0:
                    alpha_next = alpha * shrink / z + acc
                else:
                    new_beta[r - 1] = acc
            for l in range(1, n_modes):
                c += beta[l - 1] * g_full[j if g_full.shape[0] > 1 else 0, l]
            alpha = alpha_next
            beta[:] = new_beta
        out[i] = np.exp(-alpha * x0 - c)


def conditional_mean_tables(kernel: Kernel, n_steps: int, horizon: float, b: float, x0: float,
                            lam: float, n_interp: int = 16) -> dict[str, np.ndarray]:
    """Cell propagators of the linear system (46) for M and the memory of M.

    With state (M, y) and y_l = sqrt(omega_l) P_l, a cell maps the start state s
    to ``phi_full`` s + ``g_full``[j], and the immigration of (47) is
    A(t_j + tau) = ``table``[j, tau] + u^T e^{Lambda tau} V^T s with
    u = ``u_modes``.  For x0 = 0 the tables are the same in every cell.
    """
    h = horizon / n_steps
    values, vectors = linear_modes(kernel, lam)
    taus = h * np.linspace(0.0, 1.0, n_interp + 1)
    starts = h * np.arange(n_steps if x0 > 0 else 1)
    forced = cell_forcing(kernel, taus, starts, b, x0, values, vectors)
    u_modes = np.concatenate([[0.0], np.sqrt(kernel.omega)]) @ vectors
    table = input_function(kernel, starts[:, None] + taus[None, :], b, x0) + forced @ u_modes
    return {
        "values": values,
        "vectors": vectors,
        "u_modes": u_modes,
        "phi_full": (vectors * np.exp(values * h)) @ vectors.T,
        "g_full": np.ascontiguousarray(forced[:, -1, :] @ vectors.T),
        "table": np.ascontiguousarray(table),
    }


def conditional_mean_transform(kernel: Kernel, q: np.ndarray, n_steps: int, horizon: float, b: float,
                               x0: float, lam: float, nu: float, n_nodes: int = 24) -> np.ndarray:
    """E exp(-q Z_T) of the conditional-mean scheme (46)-(47) with ideal transitions."""
    _check_model(horizon, b, x0, lam, nu)
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    q = np.atleast_1d(np.asarray(q, dtype=np.complex128))
    h = horizon / n_steps
    a = kernel.d_n + lam * kernel.c_n
    t = conditional_mean_tables(kernel, n_steps, horizon, b, x0, lam)
    nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
    nonzero = q != 0
    values = np.empty(int(nonzero.sum()), dtype=np.complex128)
    _conditional_mean_kernel(q[nonzero], t["phi_full"], t["g_full"], t["table"], t["values"], t["vectors"],
                             t["u_modes"], np.exp(-a * h), -np.expm1(-a * h) / a, a,
                             (nu * kernel.c_n) ** 2, h, 0.5 * (nodes + 1.0), 0.5 * weights, values, x0,
                             n_steps)
    out = np.ones(q.size, dtype=np.complex128)
    out[nonzero] = values
    return out


def inversion_abscissae(x: float, a_par: float = 18.4, n_terms: int = 30, m_terms: int = 12) -> np.ndarray:
    """Points at which the Abate-Whitt Euler algorithm needs the transform to invert at x > 0."""
    if x <= 0:
        raise ValueError("x must be positive")
    k = np.arange(n_terms + m_terms + 1)
    return (a_par + 2j * np.pi * k) / (2.0 * x)


def euler_inversion(values: np.ndarray, x: float, a_par: float = 18.4, n_terms: int = 30,
                    m_terms: int = 12) -> float:
    """Abate-Whitt Euler inversion of ``values`` = F_hat(inversion_abscissae(x)) at x."""
    terms = np.real(values) * (-1.0) ** np.arange(values.size)
    terms[0] *= 0.5
    partial = np.cumsum(terms)
    smoothing = comb(m_terms, np.arange(m_terms + 1)) / 2.0**m_terms
    return float(np.exp(a_par / 2.0) / x * np.dot(smoothing, partial[n_terms:n_terms + m_terms + 1]))


def window_probability(transform: Callable[[np.ndarray], np.ndarray], x: float) -> float:
    """P(V <= x) from the Laplace transform q -> E exp(-q V) of V >= 0."""
    q = inversion_abscissae(x)
    return euler_inversion(transform(q) / q, x)


def put_price(transform: Callable[[np.ndarray], np.ndarray], strike: float) -> float:
    """Normalised put K^{-1} E (K - V)^+ from the Laplace transform of V >= 0."""
    q = inversion_abscissae(strike)
    return euler_inversion(transform(q) / q**2, strike) / strike
