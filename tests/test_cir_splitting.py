"""CIR schemes (43), (46)-(47) and the splitting stages of Section 6.6."""

import numpy as np
import pytest

from src.cir import coupled_residual, simulate_conditional_mean, simulate_frozen_memory
from src.splitting import (drift_flow, drift_lower_bound, pure_diffusion_sample, pure_diffusion_window,
                           shinozaki_first_sc_state, simulate_strang)
from src.transforms import conditional_mean_transform, frozen_memory_transform


@pytest.mark.parametrize("x0,lam", [(0.0, 0.0), (0.5, 1.0)])
def test_frozen_memory_sampler_matches_its_affine_transform(kernel_small, x0, lam):
    q = 5.0
    out = simulate_frozen_memory(kernel_small, 64, 1.0, 1.0, x0, lam, 1.0, 40_000, 11)
    sample = np.exp(-q * out["terminal"])
    exact = frozen_memory_transform(kernel_small, q, 64, 1.0, 1.0, x0, lam, 1.0)[0].real
    assert abs(sample.mean() - exact) < 5 * sample.std() / np.sqrt(sample.size)
    assert out["terminal"].min() >= 0 and out["immigration_proxy"].min() >= 0


@pytest.mark.parametrize("x0,lam", [(0.0, 0.0), (0.5, 1.0)])
def test_conditional_mean_sampler_matches_its_affine_transform(kernel_small, x0, lam):
    q = 5.0
    terminal = simulate_conditional_mean(kernel_small, 64, 1.0, 1.0, x0, lam, 1.0, 8, 40_000, 12)
    sample = np.exp(-q * terminal)
    exact = conditional_mean_transform(kernel_small, q, 64, 1.0, 1.0, x0, lam, 1.0)[0].real
    assert abs(sample.mean() - exact) < 5 * sample.std() / np.sqrt(sample.size) + 2e-3


@pytest.mark.parametrize("scheme", ["frozen", "conditional"])
def test_same_path_error_shrinks_with_the_mesh(kernel_small, scheme):
    errors = [coupled_residual(kernel_small, scheme, n, 4, 1.0, 1.0, 0.0, 0.0, 1.0, 2000, 3)["abs_error"][-1]
              for n in (32, 512)]
    assert errors[1] < errors[0]


def test_drift_flow_respects_the_lower_bound_of_theorem_6_12(kernel_small):
    tau = 0.01
    matrix, offset = drift_flow(kernel_small, tau, 1.0)
    bound = drift_lower_bound(kernel_small, tau, 1.0)
    rng = np.random.default_rng(0)
    states = rng.exponential(1.0, (100, offset.size))
    states[0] = 0.0
    assert np.all(states @ matrix.T[:, 0] + offset[0] >= bound * (1 - 1e-10))


def test_drift_flow_is_a_semigroup(kernel_small):
    m1, g1 = drift_flow(kernel_small, 0.01, 1.0)
    m2, g2 = drift_flow(kernel_small, 0.02, 1.0)
    assert np.allclose(m1 @ m1, m2, atol=1e-9)
    assert np.allclose(m1 @ g1 + g1, g2, atol=1e-9)


def test_strang_terminal_value_obeys_the_drift_bound(kernel_small):
    terminal = simulate_strang(kernel_small, 32, 1.0, 1.0, 1.0, 4000, 2)
    assert terminal.min() >= drift_lower_bound(kernel_small, 1.0 / 64, 1.0) * (1 - 1e-10)


@pytest.mark.parametrize("x", [0.0, 0.05, 1.0, 10.0])
def test_pure_diffusion_window_mass_is_bounded(x):
    c_n, tau = 4.0, 0.05
    for a in (1e-4, 1e-2, 0.5):
        mass = pure_diffusion_window(x, a, c_n, 1.0, tau)
        assert -1e-12 <= mass <= 2 * a / (c_n**2 * tau) + 1e-12


def test_pure_diffusion_sampler_matches_the_series():
    rng = np.random.default_rng(5)
    values = pure_diffusion_sample(0.4, 3.0, 1.0, 0.1, 400_000, rng)
    empirical = np.mean((values > 0) & (values <= 0.3))
    assert empirical == pytest.approx(pure_diffusion_window(0.4, 0.3, 3.0, 1.0, 0.1), abs=0.004)
    assert values.mean() == pytest.approx(0.4, abs=0.01)


def test_shinozaki_state_is_negative_exactly_for_large_c(kernel_small, kernel_rough):
    assert shinozaki_first_sc_state(kernel_small, 0.1, 1.0, 1.0) > 0  # C_n = 3 < 4b/nu^2
    assert shinozaki_first_sc_state(kernel_small, 0.1, 0.5, 1.0) < 0


def test_invalid_step_counts_are_rejected(kernel_small):
    with pytest.raises(ValueError):
        simulate_frozen_memory(kernel_small, 0, 1.0, 1.0, 0.0, 0.0, 1.0, 10, 1)
    with pytest.raises(ValueError):
        drift_flow(kernel_small, 0.0, 1.0)
