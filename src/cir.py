"""Sampling of the two CIR schemes of Section 6 (eqs (43), (46)-(47)).

A CIR cell dY = (A - a Y) dt + sigma sqrt(Y) dB with constant A is sampled
exactly from c chi^2_{4A/sigma^2}(y e^{-ah} / c), c = sigma^2 (1 - e^{-ah}) / (4a),
through its Poisson-gamma mixture.  Each block of paths has its own seed.
"""

import numpy as np
from numba import njit, prange

from data.generate_synthetic import brownian_increment
from src.kernel import Kernel
from src.schemes import chunk_bounds, euler_coefficients
from src.transforms import conditional_mean_tables, input_function


@njit(cache=True)
def cir_step(y: float, immigration: float, a: float, sig2: float, h: float) -> float:
    """Exact CIR (a > 0) or squared-Bessel (a = 0) transition over time h."""
    if a > 0.0:
        c = -sig2 * np.expm1(-a * h) / (4.0 * a)
    else:
        c = sig2 * h / 4.0
    half_nc = 0.5 * y * np.exp(-a * h) / c
    shape = 2.0 * immigration / sig2 + np.random.poisson(half_nc)
    if shape <= 0.0:
        return 0.0
    return 2.0 * c * np.random.standard_gamma(shape)


@njit(cache=True, parallel=True)
def _frozen_kernel(immigration, decay, phi, omega, a, sig2, h, x0, bounds, seed, terminal, previous,
                   last_input):
    n_steps = immigration.size
    for c in prange(bounds.size - 1):
        np.random.seed(seed + c)
        p = np.empty(omega.size)
        for i in range(bounds[c], bounds[c + 1]):
            p[:] = 0.0
            y = x0
            for j in range(n_steps):
                total = immigration[j]
                for l in range(omega.size):
                    total += omega[l] * p[l]
                    p[l] = decay[l] * p[l] + phi[l] * y
                if j == n_steps - 1:
                    previous[i] = y
                    last_input[i] = total
                y = cir_step(y, total, a, sig2, h)
            terminal[i] = y


def simulate_frozen_memory(kernel: Kernel, n_steps: int, horizon: float, b: float, x0: float, lam: float,
                           nu: float, n_paths: int, seed: int, n_chunks: int = 64) -> dict[str, np.ndarray]:
    """Frozen-memory scheme (43).

    Returns ``terminal`` (Yhat_T), ``previous`` (Yhat_{T-h}) and
    ``immigration_proxy`` (I_hat = A_{N-1} / C_n).
    """
    if n_steps < 1 or n_paths < 1:
        raise ValueError("n_steps and n_paths must be positive")
    h = horizon / n_steps
    immigration = input_function(kernel, h * np.arange(n_steps), b, x0).astype(np.float64)
    terminal, previous, last_input = np.empty(n_paths), np.empty(n_paths), np.empty(n_paths)
    _frozen_kernel(immigration, np.exp(-kernel.rho * h), -np.expm1(-kernel.rho * h) / kernel.rho,
                   kernel.omega, kernel.d_n + lam * kernel.c_n, (nu * kernel.c_n) ** 2, h, x0,
                   chunk_bounds(n_paths, n_chunks), seed, terminal, previous, last_input)
    return {"terminal": terminal, "previous": previous, "immigration_proxy": last_input / kernel.c_n}


@njit(cache=True, parallel=True)
def _conditional_mean_paths(table, expo, v0, growth, rows, g_modes, taus_index, taus_weight, a, sig2, h,
                            x0, bounds, seed, terminal, n_steps):
    n_modes = expo.size
    substeps = rows.shape[0]
    for c in prange(bounds.size - 1):
        np.random.seed(seed + c)
        w = np.empty(n_modes)
        for i in range(bounds[c], bounds[c + 1]):
            for m in range(n_modes):
                w[m] = v0[m] * x0
            z = x0
            for j in range(n_steps):
                row = j if table.shape[0] > 1 else 0
                for k in range(substeps):
                    index = taus_index[k]
                    total = table[row, index] + taus_weight[k] * (table[row, index + 1] - table[row, index])
                    for m in range(n_modes):
                        total += rows[k, m] * w[m]
                    z = cir_step(z, max(total, 0.0), a, sig2, h / substeps)
                mean_end = 0.0
                forced = j if g_modes.shape[0] > 1 else 0
                for m in range(n_modes):
                    w[m] = growth[m] * w[m] + g_modes[forced, m]
                    mean_end += v0[m] * w[m]
                # the cell mean M is restarted at Z, the memory coordinates carry over
                for m in range(n_modes):
                    w[m] += v0[m] * (z - mean_end)
            terminal[i] = z


def simulate_conditional_mean(kernel: Kernel, n_steps: int, horizon: float, b: float, x0: float, lam: float,
                              nu: float, substeps: int, n_paths: int, seed: int,
                              n_chunks: int = 64) -> np.ndarray:
    """Terminal values of scheme (46)-(47).

    The inhomogeneous CIR transition of a cell is approximated by ``substeps``
    exact transitions with the immigration frozen at the sub-cell midpoints.
    """
    if n_steps < 1 or substeps < 1 or n_paths < 1:
        raise ValueError("n_steps, substeps and n_paths must be positive")
    h = horizon / n_steps
    tables = conditional_mean_tables(kernel, n_steps, horizon, b, x0, lam)
    n_interp = tables["table"].shape[1] - 1
    position = (np.arange(substeps) + 0.5) / substeps * n_interp
    index = np.minimum(position.astype(np.int64), n_interp - 1)
    taus = (np.arange(substeps) + 0.5) / substeps * h
    vectors, values = tables["vectors"], tables["values"]
    # modal state w = V^T (M, y)
    rows = np.ascontiguousarray(tables["u_modes"][None, :] * np.exp(np.outer(taus, values)))
    terminal = np.empty(n_paths)
    _conditional_mean_paths(tables["table"], values, np.ascontiguousarray(vectors[0]), np.exp(values * h), rows,
                            np.ascontiguousarray(tables["g_full"] @ vectors), index, position - index,
                            kernel.d_n + lam * kernel.c_n, (nu * kernel.c_n) ** 2, h, x0,
                            chunk_bounds(n_paths, n_chunks), seed, terminal, n_steps)
    return terminal


@njit(cache=True, parallel=True)
def _coupled_kernel(det, lin, gain, decay, phi, diff, x0, h, a, f_fine, f_coarse, fine_decay, fine_phi, omega,
                    substeps, frozen, table, expo, v0, rows, g_modes, growth, bounds, seed, abs_error,
                    abs_residual):
    n_fine = det.size
    n_coarse = n_fine // substeps
    step = h
    for c in prange(bounds.size - 1):
        np.random.seed(seed + c)
        p_ref = np.empty(gain.size)
        q_z = np.empty(gain.size)  # memory of Z on the fine mesh
        p_frozen = np.empty(gain.size)
        w = np.empty(expo.size)
        for i in range(bounds[c], bounds[c + 1]):
            p_ref[:] = 0.0
            q_z[:] = 0.0
            p_frozen[:] = 0.0
            for m in range(expo.size):
                w[m] = v0[m] * x0
            x = x0
            z = x0
            for j in range(n_coarse):
                row = j if table.shape[0] > 1 else 0
                if frozen:
                    total = f_coarse[j]
                    for l in range(omega.size):
                        total += omega[l] * p_frozen[l]
                        p_frozen[l] = np.exp(-fine_decay[l] * substeps) * p_frozen[l] + z * (
                            1.0 - np.exp(-fine_decay[l] * substeps)) / (fine_decay[l] / step)
                for k in range(substeps):
                    n = j * substeps + k
                    if not frozen:
                        total = table[row, k]
                        for m in range(expo.size):
                            total += rows[k, m] * w[m]
                    memory = 0.0
                    for l in range(omega.size):
                        memory += omega[l] * q_z[l]
                        q_z[l] = np.exp(-fine_decay[l]) * q_z[l] + fine_phi[l] * z
                    abs_residual[c, n] += abs(total - f_fine[n] - memory)
                    dw = brownian_increment(np.sqrt(step))
                    increment = diff * np.sqrt(max(x, 0.0)) * dw
                    ref = x + det[n] + lin * x + increment
                    for l in range(gain.size):
                        ref += gain[l] * p_ref[l]
                        p_ref[l] = decay[l] * p_ref[l] + phi[l] * x
                    x = ref
                    z += (total - a * z) * step + diff * np.sqrt(max(z, 0.0)) * dw
                    abs_error[c, n] += abs(x - z)
                if not frozen:
                    mean_end = 0.0
                    forced = j if g_modes.shape[0] > 1 else 0
                    for m in range(expo.size):
                        w[m] = growth[m] * w[m] + g_modes[forced, m]
                        mean_end += v0[m] * w[m]
                    for m in range(expo.size):
                        w[m] += v0[m] * (z - mean_end)


def coupled_residual(kernel: Kernel, scheme: str, n_steps: int, substeps: int, horizon: float, b: float,
                     x0: float, lam: float, nu: float, n_paths: int, seed: int,
                     n_chunks: int = 64) -> dict[str, np.ndarray]:
    """Same-path comparison of a CIR scheme with X^n, for eqs (44)-(45).

    Both processes are integrated on the sub-mesh h/``substeps`` with the same
    Brownian increments (X^n by scheme (31), the CIR scheme by full truncation).
    ``scheme`` is "frozen" or "conditional".  Returns ``times``, ``abs_error``
    (E|X_t - Z_t|) and ``abs_residual`` (E|R_Z(t)| with the drift residual
    R_Z = A - f - m * Z).
    """
    if scheme not in ("frozen", "conditional"):
        raise ValueError("scheme must be 'frozen' or 'conditional'")
    if n_steps < 1 or substeps < 1 or n_paths < 1:
        raise ValueError("n_steps, substeps and n_paths must be positive")
    n_fine = n_steps * substeps
    h, step = horizon / n_steps, horizon / n_fine
    coef = euler_coefficients(kernel, n_fine, horizon, b, x0, lam, nu)
    tables = conditional_mean_tables(kernel, n_steps, horizon, b, x0, lam, n_interp=substeps)
    vectors, values = tables["vectors"], tables["values"]
    taus = np.arange(substeps) * step
    rows = np.ascontiguousarray(tables["u_modes"][None, :] * np.exp(np.outer(taus, values)))
    bounds = chunk_bounds(n_paths, n_chunks)
    abs_error = np.zeros((bounds.size - 1, n_fine))
    abs_residual = np.zeros((bounds.size - 1, n_fine))
    f_fine = input_function(kernel, step * np.arange(n_fine), b, x0).astype(np.float64)
    f_coarse = input_function(kernel, h * np.arange(n_steps), b, x0).astype(np.float64)
    _coupled_kernel(coef.det, coef.lin, coef.gain, coef.decay, coef.phi, coef.diff, coef.x0, step,
                    kernel.d_n + lam * kernel.c_n, f_fine, f_coarse, kernel.rho * step,
                    -np.expm1(-kernel.rho * step) / kernel.rho, kernel.omega, substeps, scheme == "frozen",
                    tables["table"], values, np.ascontiguousarray(vectors[0]), rows,
                    np.ascontiguousarray(tables["g_full"] @ vectors), np.exp(values * h), bounds, seed,
                    abs_error, abs_residual)
    return {
        "times": step * np.arange(1, n_fine + 1),
        "abs_error": abs_error.sum(axis=0) / n_paths,
        "abs_residual": abs_residual.sum(axis=0) / n_paths,
    }
