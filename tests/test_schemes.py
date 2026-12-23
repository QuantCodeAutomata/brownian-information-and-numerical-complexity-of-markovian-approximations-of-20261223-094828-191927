"""Euler scheme (31): coefficients, response kernel, couplings."""

import numpy as np
import pytest
from scipy.integrate import trapezoid

from src.coupling import bridge_conditional_error, coupled_hierarchy
from src.kernel import ell_value, kernel_value, memory_value
from src.schemes import euler_coefficients, response_kernel, simulate_moments, simulate_paths


def test_coefficients_integrate_input_and_memory_exactly(kernel_small) -> None:
    k = kernel_small
    coef = euler_coefficients(k, 8, 1.0, 1.0, 0.5, 1.0, 1.0)
    s = np.linspace(0.0, coef.h, 40001)
    expected = trapezoid(k.c_n * (1.0 + 0.5 * ell_value(k, 3 * coef.h + s)), s)
    assert coef.det[3] == pytest.approx(expected, rel=1e-6)
    # weight of Y_j: -a h + int_0^h (m * 1)(u) du
    memory = trapezoid(memory_value(k, s) * (coef.h - s), s)
    assert coef.lin == pytest.approx(-(k.d_n + k.c_n) * coef.h + memory, rel=1e-5)


def test_response_kernel_tracks_normalised_kernel(kernel_small) -> None:
    """Lemma 5.1."""
    n = 512
    g = response_kernel(kernel_small, n, 1.0)
    target = kernel_value(kernel_small, np.arange(n + 1) / n) / kernel_small.c_n
    assert g[0] == 1.0
    assert np.max(np.abs(g - target)) <= 2.0 * kernel_small.d_n / n


def test_positive_scheme_mean_and_reproducibility(kernel_small) -> None:
    coef = euler_coefficients(kernel_small, 256, 1.0, 1.0, 0.0, 0.0, 1.0)
    a = simulate_paths(coef, 20000, 7, True)
    b = simulate_paths(coef, 20000, 7, True)
    np.testing.assert_array_equal(a["terminal"], b["terminal"])
    # E Y_T = C_n b int_0^T g(s) ds (noise is centred)
    s = np.linspace(0, 1, 20001)
    mean = trapezoid(kernel_value(kernel_small, s), s)
    assert a["terminal"].mean() == pytest.approx(mean, rel=0.05)
    assert np.all(a["minimum"] <= a["terminal"])


def test_signed_and_positive_schemes_share_the_first_step(kernel_small) -> None:
    coef = euler_coefficients(kernel_small, 1, 1.0, 1.0, 0.0, 0.0, 1.0)
    for positive in (True, False):
        out = simulate_paths(coef, 64, 1, positive)
        np.testing.assert_allclose(out["terminal"], coef.det[0])


def test_simulate_moments_shapes_and_jensen(kernel_small) -> None:
    coef = euler_coefficients(kernel_small, 16, 1.0, 1.0, 0.0, 0.0, 1.0)
    out = simulate_moments(coef, 4000, 3, False, (2.0, 4.0), (0.5,), r_h=coef.h * 9.0)
    assert out["moment"].shape == (64, 2, 16)
    assert np.all(out["moment"][:, 1] >= out["moment"][:, 0] ** 2 - 1e-12)
    assert np.all(out["negative"] > 0)


def test_bridge_error_properties(kernel_small) -> None:
    coef = euler_coefficients(kernel_small, 256, 1.0, 1.0, 0.0, 0.0, 1.0)
    out = bridge_conditional_error(coef, [1, 4, 16, 256], 8000, 5)
    assert out["terminal"][-1] < 1e-20 and out["integrated"][-1] < 1e-20  # round-off
    assert np.all(np.diff(out["terminal"]) < 0)
    assert np.all(np.diff(out["integrated"]) < 0)
    # conditional variance is below the unconditional variance
    var = np.var(simulate_paths(coef, 40000, 9, True)["terminal"])
    assert out["terminal"][0] < var
    with pytest.raises(ValueError):
        bridge_conditional_error(coef, [257], 100, 1)
    uneven = bridge_conditional_error(coef, [3], 2000, 5)
    assert out["terminal"][1] < uneven["terminal"][0] < out["terminal"][0]


def test_coupled_hierarchy_reference_error_decreases(kernel_small) -> None:
    coefs = [euler_coefficients(kernel_small, n, 1.0, 1.0, 0.0, 0.0, 1.0) for n in (1024, 1024, 256, 64)]
    out = coupled_hierarchy(coefs, [True, True, True, True], 4000, 11)
    terminal = out["terminal"]
    np.testing.assert_array_equal(terminal[:, 0], terminal[:, 1])
    errors = [np.mean((terminal[:, 0] - terminal[:, k]) ** 2) for k in (2, 3)]
    assert 0 < errors[0] < errors[1]
    assert [e.size for e in out["abs_error"]] == [1024, 1024, 256, 64]
    assert np.all(out["abs_error"][1] == 0.0)
