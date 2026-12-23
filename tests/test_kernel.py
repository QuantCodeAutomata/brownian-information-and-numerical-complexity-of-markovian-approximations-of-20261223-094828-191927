"""Kernel conditions (1) and resolvent identities (Lemma 4.1)."""

import numpy as np
import pytest
from scipy.integrate import quad

from src import config
from src.kernel import (
    admissibility_report,
    boundary_constant,
    build_kernel,
    ell_value,
    frozen_bridge_variance,
    kernel_value,
    laplace_kernel,
    memory_value,
)


@pytest.mark.parametrize("alpha", config.ALPHAS)
@pytest.mark.parametrize("c_n", [1.5, 4.0, 10.0])
def test_kernel_is_admissible(alpha: float, c_n: float) -> None:
    kernel = build_kernel(alpha, c_n, config.KERNEL_DELTA, config.KERNEL_LAMBDA_MIN)
    t = np.logspace(-10, 0, 500)
    assert kernel_value(kernel, np.array(0.0)) == pytest.approx(c_n)
    assert np.all(kernel_value(kernel, t) <= t**-alpha * (1 + 1e-12))
    report = admissibility_report(kernel, 1.0)
    assert report["max_k_over_limit"] <= 1.0 + 1e-12
    assert report["min_k_over_limit_on_eta_T"] > 0.3


def test_resolvent_roots_interlace_and_are_zeros(kernel_small) -> None:
    lam, rho = kernel_small.lam, kernel_small.rho
    assert rho.size == lam.size - 1
    assert np.all((rho > lam[:-1]) & (rho < lam[1:]))
    assert np.all(kernel_small.omega > 0)
    scale = laplace_kernel(0.0, lam, kernel_small.w)
    residual = [abs(laplace_kernel(-r, lam, kernel_small.w)) for r in rho]
    assert max(residual) < 1e-6 * scale


def test_memory_kernel_solves_resolvent_equation(kernel_small) -> None:
    """khat_n(z) (z + d_n - mhat_n(z)) = C_n."""
    k = kernel_small
    for z in [0.1, 1.0, 10.0, 1e3]:
        m_hat = np.sum(k.omega / (z + k.rho))
        assert laplace_kernel(z, k.lam, k.w) * (z + k.d_n - m_hat) == pytest.approx(k.c_n, rel=1e-8)
    assert memory_value(k, np.array(0.0)) > 0


def test_resolvent_density_of_first_kind(kernel_small) -> None:
    """int_0^t k_n(t - s) l_n(s) ds plus the atom-free identity khat lhat = 1/z."""
    k = kernel_small
    for z in [0.5, 2.0, 20.0]:
        l_hat = 1.0 / (k.khat0 * z) + np.sum(k.omega / (k.c_n * k.rho) / (z + k.rho))
        assert laplace_kernel(z, k.lam, k.w) * (l_hat + 1.0 / k.c_n) == pytest.approx(1.0 / z, rel=1e-7)
    assert ell_value(k, np.array(1.0)) > 0


def test_boundary_constant() -> None:
    assert boundary_constant(0.25, 1.0, 0.0, 1.0, 1.0) == (1.0, 2.0)
    b_partial, gamma_t = boundary_constant(0.25, 1.0, 0.5, 1.0, 1.0)
    assert b_partial > 1.0 and gamma_t == pytest.approx(2 * b_partial)


def test_invalid_kernel_rejected() -> None:
    with pytest.raises(ValueError):
        build_kernel(0.25, -1.0, config.KERNEL_DELTA, config.KERNEL_LAMBDA_MIN)


def test_frozen_bridge_variance_matches_quadrature() -> None:
    kernel = build_kernel(0.25, 3.0, config.KERNEL_DELTA, config.KERNEL_LAMBDA_MIN)
    n_cells, h = 4, 0.25
    expected = 0.0
    for cell in range(n_cells):
        start, stop = cell * h, (cell + 1) * h
        value = lambda s: float(kernel_value(kernel, np.array([1.0 - s]))[0])
        first = quad(value, start, stop)[0]
        square = quad(lambda s: value(s) ** 2, start, stop)[0]
        mean_x = np.sum(kernel.w / kernel.lam * -np.expm1(-kernel.lam * (start + stop) / 2))
        expected += mean_x * (square - first**2 / h)
    assert frozen_bridge_variance(kernel, n_cells, 1.0, 1.0, 1.0) == pytest.approx(expected, rel=1e-8)
