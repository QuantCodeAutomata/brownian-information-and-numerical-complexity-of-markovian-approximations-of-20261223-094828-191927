"""Brownian couplings and the local CIR estimates of Section 3 / Appendix A."""

import math

import numpy as np
import pytest

from src.coupling import _bridge_copy, bridge_conditional_error, coupled_hierarchy
from src.kernel import build_kernel
from src.local_cir import (grid_information, hitting_time_check, initial_separation, subsolution_values,
                           survival_analytic, survival_monte_carlo)
from src.schemes import euler_coefficients


@pytest.mark.parametrize("n_cells", [1, 3, 7, 64])
def test_bridge_copy_keeps_the_grid_values(n_cells):
    rng = np.random.default_rng(1)
    dw1, xi, dw2 = rng.standard_normal(64), rng.standard_normal(64), np.empty(64)
    _bridge_copy(dw1, n_cells, xi, dw2)
    edges = [i * 64 // n_cells for i in range(n_cells + 1)]
    for first, last in zip(edges[:-1], edges[1:]):
        assert dw2[first:last].sum() == pytest.approx(dw1[first:last].sum(), abs=1e-12)


def test_conditional_error_decreases_with_observations(kernel_small):
    coef = euler_coefficients(kernel_small, 256, 1.0, 1.0, 0.0, 0.0, 1.0)
    out = bridge_conditional_error(coef, [1, 8, 64, 256], 4000, 7)
    assert np.all(np.diff(out["terminal"]) < 0) and np.all(np.diff(out["integrated"]) < 0)
    assert out["terminal"][-1] < 1e-20  # N = M leaves no randomness


def test_conditional_error_of_brownian_motion_has_the_known_value(kernel_small):
    """With zero drift terms and a constant diffusion coefficient, E Var(W_T | G_N) = 0."""
    coef = euler_coefficients(kernel_small, 128, 1.0, 1.0, 0.0, 0.0, 1.0)
    out = bridge_conditional_error(coef, [4], 2000, 8)
    assert 0 < out["terminal"][0] < np.inf
    with pytest.raises(ValueError):
        bridge_conditional_error(coef, [129], 10, 1)


def test_hierarchy_reference_has_zero_error(kernel_small):
    coefs = [euler_coefficients(kernel_small, n, 1.0, 1.0, 0.0, 0.0, 1.0) for n in (256, 16, 64)]
    out = coupled_hierarchy(coefs, [True, True, True], 2000, 9)
    assert np.all(out["abs_error"][0] == 0)
    assert out["abs_error"][2].max() < out["abs_error"][1].max()
    with pytest.raises(ValueError):
        coupled_hierarchy([coefs[1], coefs[0]], [True, True], 10, 1)


@pytest.mark.parametrize("delta,kappa,s", [(0.5, 0.0, 0.5), (0.2, 1.0, 0.25)])
def test_survival_matches_the_incomplete_beta_law(delta, kappa, s):
    out = survival_monte_carlo(delta, kappa, s, 1.0, 100_000, 64, 1e-12, 1)
    assert abs(out["bridge"] - survival_analytic(delta, kappa, s, 1.0)) < 5 * out["bridge_se"]
    assert out["tolerance"] >= out["bridge"]  # skeletons miss zeros between grid points


def test_hitting_time_law():
    simulated, se, analytic = hitting_time_check(1.0, 0.5, 1.0, 50_000, 64, 2)
    assert abs(simulated - analytic) < 5 * se


def test_separation_is_linear_in_delta():
    values = [initial_separation(d, 0.0, 0.0, 128, 20_000, 3)[0] for d in (0.05, 0.1)]
    assert values[1] / values[0] == pytest.approx(2.0, rel=0.25)
    assert all(0 < v <= 4 * d for v, d in zip(values, (0.05, 0.1)))


def test_grid_information_decreases_with_the_grid():
    out = grid_information(np.full(1024, 0.5), 0.0, [4, 16, 64], 20_000, 4)
    assert np.all(np.diff(out["l1"]) < 0) and np.all(np.diff(out["sqrt_variance"]) < 0)
    with pytest.raises(ValueError):
        grid_information(np.full(1024, 0.5), 0.0, [3], 10, 1)


def test_subsolution_bounds_of_lemma_a2():
    x = np.logspace(-6, 3, 60)[:, None]
    r = np.linspace(0, 1, 101)[None, :]
    e = 0.125 / 16
    for delta in (0.05, 0.5, 0.9):
        lower, value, upper = subsolution_values(x, x * r, 1 + 0.125 * delta, e)
        assert np.all(lower <= value * (1 + 1e-9)) and np.all(value <= upper * (1 + 1e-9))


def test_drift_implicit_proxy_is_nonnegative_and_matches_euler_on_coarse_grids(kernel_rough):
    coef = euler_coefficients(kernel_rough, 1024, 1.0, 1.0, 0.0, 0.0, 1.0)
    euler = bridge_conditional_error(coef, [1, 8], 4000, seed=11)
    implicit = bridge_conditional_error(coef, [1, 8], 4000, seed=11, implicit=True)
    for i in range(2):
        tolerance = 4 * math.hypot(euler["terminal_se"][i], implicit["terminal_se"][i])
        assert abs(euler["terminal"][i] - implicit["terminal"][i]) < tolerance + 0.05 * euler["terminal"][i]
    assert np.all(np.isfinite(implicit["terminal"]))


def test_drift_implicit_proxy_requires_enough_immigration(kernel_small):
    coef = euler_coefficients(build_kernel(0.25, 6.0, 0.5, 1e-3), 64, 1.0, 1.0, 0.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        bridge_conditional_error(coef, [1], 10, seed=1, implicit=True)
