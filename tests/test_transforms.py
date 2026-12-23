"""Laplace transforms (Theorem 6.4, schemes (43) and (46)-(47)) and inversion."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp, trapezoid
from scipy.stats import gamma as gamma_dist

from src.schemes import euler_coefficients, simulate_paths
from src.transforms import (
    conditional_mean_transform,
    exact_transform,
    frozen_memory_transform,
    input_function,
    put_price,
    window_probability,
)


def test_exact_transform_matches_stiff_solver(kernel_small) -> None:
    k = kernel_small
    x0, lam, u, q = 0.5, 1.0, 1.0, 5.0
    a, c_n = k.d_n + lam * k.c_n, k.c_n

    def rhs(t: float, v: np.ndarray) -> np.ndarray:
        p, z = v[0], v[1:-1]
        dp = -a * p + np.dot(k.omega / c_n, z) - c_n**2 * p**2 / 2
        dc = p * input_function(k, np.array(1.0 - t), 1.0, x0)
        return np.concatenate([[dp], c_n * p - k.rho * z, [dc]])

    y0 = np.concatenate([[q], np.full(k.rho.size, u), [u * input_function(k, np.array(1.0), 1.0, x0) / c_n]])
    sol = solve_ivp(rhs, (0, 1), y0, method="Radau", rtol=1e-10, atol=1e-12)
    expected = np.exp(-sol.y[0, -1] * x0 - sol.y[-1, -1])
    value = exact_transform(k, np.array([q]), 1.0, 1.0, x0, lam, 1.0, u=u)[0]
    assert value.real == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("scheme", [frozen_memory_transform, conditional_mean_transform])
def test_cir_schemes_converge_to_exact_transform(kernel_small, scheme) -> None:
    q = np.array([0.0, 0.5, 5.0, 50.0])
    exact = exact_transform(kernel_small, q, 1.0, 1.0, 0.0, 0.0, 1.0).real
    errors = [
        np.abs(scheme(kernel_small, q, n, 1.0, 1.0, 0.0, 0.0, 1.0).real - exact).max() for n in (512, 4096)
    ]
    assert exact[0] == pytest.approx(1.0)
    assert errors[1] < errors[0] / 4


def test_frozen_memory_transform_matches_monte_carlo(kernel_small) -> None:
    """One cell: Yhat_T is the CIR transition with immigration C_n b."""
    k = kernel_small
    a, sig2, h = k.d_n, k.c_n**2, 1.0
    c_h = sig2 * -np.expm1(-a * h) / (4 * a)
    rng = np.random.default_rng(1)
    draws = c_h * rng.chisquare(4 * k.c_n / sig2, 400_000)
    value = frozen_memory_transform(k, np.array([2.0]), 1, 1.0, 1.0, 0.0, 0.0, 1.0)[0].real
    assert value == pytest.approx(np.exp(-2.0 * draws).mean(), abs=3e-3)


def test_inversion_recovers_gamma_cdf_and_put() -> None:
    transform = lambda q: (1.0 + q) ** -1.5
    x = 0.3
    assert window_probability(transform, x) == pytest.approx(gamma_dist.cdf(x, 1.5), abs=1e-6)
    s = np.linspace(0, x, 200001)
    put = trapezoid(gamma_dist.cdf(s, 1.5), s) / x
    assert put_price(transform, x) == pytest.approx(put, abs=1e-6)


def test_window_probability_matches_fine_euler(kernel_small) -> None:
    x = float(np.exp(-1.5))
    exact = window_probability(lambda q: exact_transform(kernel_small, q, 1.0, 1.0, 0.0, 0.0, 1.0), x)
    coef = euler_coefficients(kernel_small, 2**14, 1.0, 1.0, 0.0, 0.0, 1.0)
    sample = simulate_paths(coef, 20000, 2, True)["terminal"]
    assert np.mean(np.abs(sample) <= x) == pytest.approx(exact, abs=0.02)


def test_invalid_arguments(kernel_small) -> None:
    with pytest.raises(ValueError):
        exact_transform(kernel_small, np.array([-1.0]), 1.0, 1.0, 0.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        frozen_memory_transform(kernel_small, np.array([1.0]), 0, 1.0, 1.0, 0.0, 0.0, 1.0)
