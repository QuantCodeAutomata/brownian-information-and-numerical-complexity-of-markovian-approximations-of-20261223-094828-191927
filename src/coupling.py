"""Brownian couplings: conditionally independent bridges and nested meshes.

``bridge_conditional_error`` estimates E Var(X | G_N) = E (X1 - X2)^2 / 2 from two
solutions whose Brownian paths share the values at the grid points and have
conditionally independent bridges inside the cells (proof of Lemma 3.1, Lemma A.1).
``coupled_hierarchy`` runs scheme (31) on nested meshes driven by one path.
"""

import numpy as np
from numba import njit, prange

from data.generate_synthetic import brownian_increment
from src.schemes import EulerCoefficients, chunk_bounds, euler_step, implicit_sqrt_step, sigma0


@njit(cache=True, fastmath=True)
def _run(dw, det, lin, gain, decay, phi, diff, x0, h, damping, positive, implicit, p):
    """Terminal value and left Riemann sum of one path driven by ``dw``."""
    p[:] = 0.0
    y = x0
    integral = 0.0
    for j in range(det.size):
        integral += y
        if implicit:
            y = implicit_sqrt_step(y, p, det[j], lin, gain, decay, phi, damping, diff, h, dw[j])
        else:
            y = euler_step(y, p, det[j], lin, gain, decay, phi, diff * sigma0(y, positive) * dw[j])
    return y, integral * h


@njit(cache=True, fastmath=True)
def _bridge_copy(dw1, n_cells, xi, dw2):
    """Fill ``dw2`` with an independent bridge sharing the cell sums of ``dw1``.

    Cell i consists of the fine steps [i M // N, (i + 1) M // N).
    """
    for i in range(n_cells):
        first = i * dw1.size // n_cells
        last = (i + 1) * dw1.size // n_cells
        total1 = 0.0
        total_xi = 0.0
        for k in range(first, last):
            total1 += dw1[k]
            total_xi += xi[k]
        shift = (total1 - total_xi) / (last - first)
        for k in range(first, last):
            dw2[k] = xi[k] + shift


@njit(cache=True, fastmath=True, parallel=True)
def _bridge_kernel(det, lin, gain, decay, phi, diff, x0, h, damping, positive, implicit, cells, bounds,
                   seed, sums):
    n_steps = det.size
    for c in prange(bounds.size - 1):
        np.random.seed(seed + c)
        p = np.empty(gain.size)
        dw1 = np.empty(n_steps)
        dw2 = np.empty(n_steps)
        xi = np.empty(n_steps)
        sq = np.sqrt(h)
        for i in range(bounds[c], bounds[c + 1]):
            for j in range(n_steps):
                dw1[j] = brownian_increment(sq)
            y1, a1 = _run(dw1, det, lin, gain, decay, phi, diff, x0, h, damping, positive, implicit, p)
            for level in range(cells.size):
                for j in range(n_steps):
                    xi[j] = brownian_increment(sq)
                _bridge_copy(dw1, cells[level], xi, dw2)
                y2, a2 = _run(dw2, det, lin, gain, decay, phi, diff, x0, h, damping, positive, implicit, p)
                sx = 0.5 * (y1 - y2) ** 2
                sa = 0.5 * (a1 - a2) ** 2
                sums[c, level, 0] += sx
                sums[c, level, 1] += sx * sx
                sums[c, level, 2] += sa
                sums[c, level, 3] += sa * sa


def bridge_conditional_error(coef: EulerCoefficients, observation_cells: list[int], n_pairs: int,
                             seed: int, positive: bool = True, n_chunks: int = 64,
                             implicit: bool = False) -> dict[str, np.ndarray]:
    """E Var(Y_T | G_N) and E Var(A_T | G_N) of the fine scheme ``coef``.

    Parameters
    ----------
    observation_cells : numbers N of observation cells.  When N does not divide
        the number M of fine steps, the cell lengths differ by one fine step (a
        deterministic partition, covered by Theorem 2.1).
    n_pairs : number of path pairs.
    implicit : use the drift-implicit square-root step instead of the Euler step.

    Returns ``terminal``, ``terminal_se``, ``integrated`` and ``integrated_se``,
    one entry per N.
    """
    n_fine = coef.n_steps
    if any(n < 1 or n > n_fine for n in observation_cells):
        raise ValueError("observation grids must have between 1 and M cells")
    if n_pairs < 2:
        raise ValueError("at least two path pairs are required")
    cells = np.array(observation_cells, dtype=np.int64)
    if implicit and coef.det.min() < 0.25 * coef.diff**2 * coef.h:
        raise ValueError("the drift-implicit step needs a cell input of at least nu^2 C_n^2 h / 4")
    bounds = chunk_bounds(n_pairs, n_chunks)
    sums = np.zeros((bounds.size - 1, cells.size, 4))
    _bridge_kernel(coef.det, coef.lin, coef.gain, coef.decay, coef.phi, coef.diff, coef.x0, coef.h,
                   coef.damping, positive, implicit, cells, bounds, seed, sums)
    total = sums.sum(axis=0) / n_pairs
    se = lambda m1, m2: np.sqrt(np.maximum(m2 - m1**2, 0.0) / (n_pairs - 1))
    return {
        "terminal": total[:, 0],
        "terminal_se": se(total[:, 0], total[:, 1]),
        "integrated": total[:, 2],
        "integrated_se": se(total[:, 2], total[:, 3]),
    }


@njit(cache=True, fastmath=True, parallel=True)
def _hierarchy_kernel(det, lin, gain, decay, phi, diff, x0, h_fine, positive, agg, sizes, offsets,
                      bounds, seed, terminal, abs_error):
    n_fine = sizes[0] * agg[0]
    for c in prange(bounds.size - 1):
        np.random.seed(seed + c)
        n_factors = gain.shape[1]
        p = np.empty(n_factors)
        dw = np.empty(n_fine)
        ref = np.empty(n_fine + 1)
        sq = np.sqrt(h_fine)
        for i in range(bounds[c], bounds[c + 1]):
            for j in range(n_fine):
                dw[j] = brownian_increment(sq)
            for k in range(agg.size):
                p[:] = 0.0
                y = x0
                if k == 0:
                    ref[0] = x0
                lk, gk, ek, fk = lin[k], gain[k], decay[k], phi[k]
                base = offsets[k]
                for j in range(sizes[k]):
                    inc = 0.0
                    for m in range(j * agg[k], (j + 1) * agg[k]):
                        inc += dw[m]
                    y = euler_step(y, p, det[base + j], lk, gk, ek, fk, diff * sigma0(y, positive[k]) * inc)
                    if k == 0:
                        ref[j + 1] = y
                    abs_error[c, base + j] += abs(y - ref[(j + 1) * agg[k] // agg[0]])
                terminal[i, k] = y


def coupled_hierarchy(coefs: list[EulerCoefficients], positive: list[bool], n_paths: int, seed: int,
                      n_chunks: int = 64) -> dict[str, object]:
    """Scheme (31) on nested meshes driven by the same Brownian path.

    ``coefs[0]`` is the finest mesh (the reference); the number of steps of every
    other mesh must divide it.  Returns ``terminal`` (paths, meshes) and
    ``abs_error``: for each mesh, E|Y_ref(t_j) - Y(t_j)| at its grid points j = 1..N.
    """
    n_fine = coefs[0].n_steps
    if any(n_fine % c.n_steps for c in coefs):
        raise ValueError("meshes must be nested in the reference mesh")
    sizes = np.array([c.n_steps for c in coefs], dtype=np.int64)
    agg = n_fine // sizes
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    bounds = chunk_bounds(n_paths, n_chunks)
    terminal = np.empty((n_paths, len(coefs)))
    abs_error = np.zeros((bounds.size - 1, int(sizes.sum())))
    _hierarchy_kernel(
        np.concatenate([c.det for c in coefs]), np.array([c.lin for c in coefs]),
        np.array([c.gain for c in coefs]), np.array([c.decay for c in coefs]),
        np.array([c.phi for c in coefs]), coefs[0].diff, coefs[0].x0, coefs[0].h,
        np.array(positive), agg, sizes, offsets, bounds, seed, terminal, abs_error)
    mean_error = abs_error.sum(axis=0) / n_paths
    return {
        "terminal": terminal,
        "abs_error": [mean_error[o:o + s] for o, s in zip(offsets, sizes)],
    }
