"""Local CIR / squared-Bessel estimates of Section 3 and Appendix A.

Process (10): dZ = (a(t) - kappa Z) dt + 2 sqrt(Z) dB, Z_0 = 0.
"""

import numpy as np
from numba import njit, prange
from scipy.special import betainc, gammainc, ive

from data.generate_synthetic import brownian_increment, brownian_increments
from src.coupling import _bridge_copy
from src.schemes import chunk_bounds


def besq_clock(kappa: float, t: float | np.ndarray) -> float | np.ndarray:
    """tau(t) with Z_t = e^{-kappa t} Y_{tau(t)}, Y a squared Bessel process."""
    if kappa == 0:
        return t
    return np.expm1(kappa * np.asarray(t)) / kappa


def survival_analytic(delta: float, kappa: float, s: float, t: float) -> float:
    """P(inf_{[s,t]} Z > 0) = I_{tau(s)/tau(t)}(1 - delta/2, delta/2) (Lemma 3.2)."""
    return float(betainc(1.0 - delta / 2.0, delta / 2.0, besq_clock(kappa, s) / besq_clock(kappa, t)))


def no_hit_probability(x: np.ndarray, y: np.ndarray, dt: float, delta: float) -> np.ndarray:
    """P(no zero in [0, dt] | Y_0 = x, Y_dt = y) for BESQ^delta, delta in (0, 2).

    Ratio of the killed and reflected transition densities,
    I_{-nu}(z) / I_{nu}(z) with nu = delta/2 - 1 and z = sqrt(x y) / dt.
    """
    nu = delta / 2.0 - 1.0
    z = np.sqrt(np.maximum(x * y, 0.0)) / dt
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = ive(-nu, z) / ive(nu, z)
    ratio = np.where(z > 1e7, 1.0, ratio)
    return np.where(z > 0, np.clip(ratio, 0.0, 1.0), 0.0)


def besq_step(z: np.ndarray, dt: float, delta: float, rng: np.random.Generator) -> np.ndarray:
    """Exact BESQ^delta transition: dt chi^2_delta(z / dt) by the Poisson-gamma mixture."""
    return 2.0 * dt * rng.standard_gamma(delta / 2.0 + rng.poisson(z / (2.0 * dt)))


def survival_monte_carlo(delta: float, kappa: float, s: float, t: float, n_paths: int, n_sub: int,
                         tol: float, seed: int) -> dict[str, float]:
    """P(inf_{[s,t]} Z > 0) from exact-transition skeletons with ``n_sub`` sub-steps.

    ``bridge`` multiplies the conditional no-hit probabilities of the skeleton
    cells (unbiased for every ``n_sub``); ``tolerance`` is the fraction of
    skeletons staying above ``tol`` (misses excursions between grid points).
    """
    if not 0 < delta < 2 or not 0 <= s < t or n_paths < 2 or n_sub < 1:
        raise ValueError("invalid survival parameters")
    rng = np.random.default_rng(seed)
    start, end = float(besq_clock(kappa, s)), float(besq_clock(kappa, t))
    n_cells = max(1, int(np.ceil(n_sub * (t - s))))
    dt = (end - start) / n_cells
    z = besq_step(np.zeros(n_paths), start, delta, rng)
    weight = np.ones(n_paths)
    above = z > tol
    for _ in range(n_cells):
        z_next = besq_step(z, dt, delta, rng)
        weight *= no_hit_probability(z, z_next, dt, delta)
        above &= z_next > tol
        z = z_next
    return {
        "bridge": float(weight.mean()),
        "bridge_se": float(weight.std(ddof=1) / np.sqrt(n_paths)),
        "tolerance": float(above.mean()),
        "tolerance_se": float(above.std(ddof=1) / np.sqrt(n_paths)),
    }


def hitting_time_check(z0: float, delta: float, length: float, n_paths: int, n_sub: int,
                       seed: int) -> tuple[float, float, float]:
    """P(T_0 > length | Z_0 = z0): simulated, its standard error, and the law z0/(2 G_{1-delta/2})."""
    rng = np.random.default_rng(seed)
    dt = length / n_sub
    z = np.full(n_paths, float(z0))
    weight = np.ones(n_paths)
    for _ in range(n_sub):
        z_next = besq_step(z, dt, delta, rng)
        weight *= no_hit_probability(z, z_next, dt, delta)
        z = z_next
    analytic = gammainc(1.0 - delta / 2.0, z0 / (2.0 * length))
    return float(weight.mean()), float(weight.std(ddof=1) / np.sqrt(n_paths)), float(analytic)


@njit(cache=True, fastmath=True)
def _cir_path(dw, immigration, kappa, dt):
    """Full-truncation Euler solution of (10) at the end of the driving increments."""
    z = 0.0
    for j in range(dw.size):
        positive = max(z, 0.0)
        z += (immigration[j] - kappa * positive) * dt + 2.0 * np.sqrt(positive) * dw[j]
    return max(z, 0.0)


@njit(cache=True, fastmath=True, parallel=True)
def _coupling_kernel(immigration, kappa, dt, n_common, cells, bounds, seed, sums):
    """Pairs sharing the first ``n_common`` increments and, after them, the cell sums."""
    n_fine = immigration.size - n_common
    for c in prange(bounds.size - 1):
        np.random.seed(seed + c)
        dw1 = np.empty(immigration.size)
        dw2 = np.empty(immigration.size)
        xi = np.empty(n_fine)
        bridge = np.empty(n_fine)
        sq = np.sqrt(dt)
        for i in range(bounds[c], bounds[c + 1]):
            for j in range(dw1.size):
                dw1[j] = brownian_increment(sq)
            z1 = _cir_path(dw1, immigration, kappa, dt)
            for level in range(cells.size):
                for j in range(n_fine):
                    xi[j] = brownian_increment(sq)
                _bridge_copy(dw1[n_common:], cells[level], xi, bridge)
                dw2[:n_common] = dw1[:n_common]
                dw2[n_common:] = bridge
                z2 = _cir_path(dw2, immigration, kappa, dt)
                values = (abs(z1 - z2), (np.sqrt(z1) - np.sqrt(z2)) ** 2)
                for k in range(2):
                    sums[c, level, 2 * k] += values[k]
                    sums[c, level, 2 * k + 1] += values[k] ** 2


def _coupled_moments(immigration: np.ndarray, kappa: float, dt: float, n_common: int, cells: list[int],
                     n_pairs: int, seed: int, n_chunks: int) -> tuple[np.ndarray, np.ndarray]:
    """Means and standard errors of |Z1 - Z2| and (sqrt Z1 - sqrt Z2)^2 per grid."""
    bounds = chunk_bounds(n_pairs, n_chunks)
    sums = np.zeros((bounds.size - 1, len(cells), 4))
    _coupling_kernel(immigration, kappa, dt, n_common, np.array(cells, dtype=np.int64), bounds, seed, sums)
    total = sums.sum(axis=0) / n_pairs
    means = total[:, [0, 2]]
    errors = np.sqrt(np.maximum(total[:, [1, 3]] - means**2, 0.0) / (n_pairs - 1))
    return means, errors


def initial_separation(delta: float, kappa: float, a0: float, steps_per_unit: int, n_pairs: int,
                       seed: int, n_chunks: int = 64) -> tuple[float, float]:
    """E |Z1 - Z2| and its standard error for the coupling of Lemma 3.1.

    Common Brownian path on [0, a0], then a unit interval with a common
    increment and conditionally independent bridges.
    """
    if delta <= 0 or kappa < 0 or not 0 <= a0 <= 1:
        raise ValueError("invalid coupling parameters")
    n_common = int(round(a0 * steps_per_unit))
    immigration = np.full(n_common + steps_per_unit, float(delta))
    means, errors = _coupled_moments(immigration, kappa, 1.0 / steps_per_unit, n_common, [1], n_pairs, seed,
                                     n_chunks)
    return float(means[0, 0]), float(errors[0, 0])


def trial_statistics(delta: float, kappa: float, h: float, n_sub: int, n_pairs: int,
                     seed: int) -> tuple[float, float]:
    """E |Z1 - Z2| after one regeneration cell [0, h] and P(S_0) of eq (52).

    The pair starts at a common zero and uses independent bridges conditional on
    the common cell increment; S_0 is the survival of the upper state on [h, 1]
    under common noise, integrated exactly from its value at h.
    """
    if not 0 < delta < 2 or not 0 < h < 1 or n_sub < 1 or n_pairs < 2:
        raise ValueError("invalid trial parameters")
    rng = np.random.default_rng(seed)
    dt = h / n_sub
    first = brownian_increments(rng, (n_sub, n_pairs), dt)
    second = brownian_increments(rng, (n_sub, n_pairs), dt)
    second += (first.sum(axis=0) - second.sum(axis=0)) / n_sub
    states = []
    for increments in (first, second):
        z = np.zeros(n_pairs)
        for dw in increments:
            positive = np.maximum(z, 0.0)
            z = z + (delta - kappa * positive) * dt + 2.0 * np.sqrt(positive) * dw
        states.append(np.maximum(z, 0.0))
    upper = np.maximum(*states)
    survival = gammainc(1.0 - delta / 2.0, upper / (2.0 * besq_clock(kappa, 1.0 - h)))
    return float(np.mean(np.abs(states[0] - states[1]))), float(np.mean(survival))


def grid_information(immigration: np.ndarray, kappa: float, cells: list[int], n_pairs: int, seed: int,
                     n_chunks: int = 64) -> dict[str, np.ndarray]:
    """Coupling statistics on [0, 1] observed on uniform grids of M ``cells``.

    ``immigration`` holds a(t) on the fine mesh.  Returns ``l1`` = E|Z1 - Z2|/2
    and ``sqrt_variance`` = E (sqrt Z1 - sqrt Z2)^2 / 2 = E Var(sqrt Z_1 | G_M)
    with their standard errors.
    """
    if any(immigration.size % m for m in cells):
        raise ValueError("every grid must divide the fine mesh")
    means, errors = _coupled_moments(np.asarray(immigration, dtype=float), kappa, 1.0 / immigration.size, 0,
                                     cells, n_pairs, seed, n_chunks)
    return {"l1": means[:, 0] / 2, "l1_se": errors[:, 0] / 2,
            "sqrt_variance": means[:, 1] / 2, "sqrt_variance_se": errors[:, 1] / 2}


def subsolution_values(x: np.ndarray, y: np.ndarray, p: float, e: float) -> tuple[np.ndarray, ...]:
    """Lower bound, F(x, y) = x^p (1-r)^2 / (1-r+e), upper bound of (53), 0 <= y <= x, x > 0."""
    z = (x - y) / x  # 1 - r from the exact difference; the upper bound is tight as r -> 1
    values = x**p * z**2 / (z + e)
    lower = x ** (p - 2.0) * (x - y) ** 2 / (1.0 + e)
    upper = 4.0 / e * x ** (p - 1.0) * ((x - y) / (np.sqrt(x) + np.sqrt(y))) ** 2
    return lower, values, upper
