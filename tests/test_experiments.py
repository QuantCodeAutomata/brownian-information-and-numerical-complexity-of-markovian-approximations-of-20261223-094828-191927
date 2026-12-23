"""Reduced runs of the experiment workflows, checking the paper's structural properties."""

import math

import numpy as np
import pytest

from exp import exp1, exp2, exp3, exp4, exp5, exp6, exp7, exp8
from src import config


def test_exp1_minimal_count_is_first_grid_below_target():
    n = np.array([2, 4, 8, 16])
    error = np.array([0.4, 0.2, 0.1, 0.05])
    count = exp1.minimal_count(n, error, 0.15)
    assert 4 < count <= 8
    assert math.isnan(exp1.minimal_count(n, error, 0.01))


def test_exp1_z_grids_follow_exponential_law():
    sizes = exp1.z_grid_sizes(2.0, 2**15)
    assert sizes == {z: math.ceil(math.exp(2.0 * z)) for z in config.E1_Z_VALUES}


def test_exp2_strong_error_decreases_with_mesh(monkeypatch, kernel_small):
    monkeypatch.setattr(config, "E2_LEVELS_LOG2", (4, 6, 8))
    rows = exp2.strong_errors(kernel_small, 0.0, 0.0, 4000)
    positive = [r for r in rows if r["scheme"] == "positive"]
    assert positive[0]["terminal_mse"] > positive[-1]["terminal_mse"] > 0
    assert 0 < exp2.rate_exponent(kernel_small, 0.0) < 1


def test_exp2_response_kernel_within_bound(kernel_small):
    rows = exp2.response_check(kernel_small)
    assert rows
    for row in rows:
        assert row["max_gap"] <= row["bound_2dh"]


def test_exp3_step_count_grows_with_mesh_exponent():
    assert exp3.step_count(1.0, 4.0) == math.ceil(math.exp(4.0))
    assert exp3.step_count(0.5, 4.0) < exp3.step_count(1.0, 4.0)


def test_exp4_step_counts_are_polynomial_and_capped():
    prescribed, executed = exp4.scheme_steps("frozen", 0.40, 3.0, False)
    assert prescribed == math.ceil(3.0 ** (2.0 / 0.40 - 1.0 + config.E4_GAMMA))
    assert executed <= config.E4_MAX_STEPS_RUN
    assert exp4.scheme_exponent("conditional", 0.40) == pytest.approx(3.0 / 0.8 + config.E4_GAMMA)


def test_exp5_moment_bound_contracts_to_squared_constant():
    bound = exp5.negative_moment_bound(0.5, np.array([2, 10, 40]), 3.0)
    assert np.all(np.diff(np.abs(bound - exp5.moment_constant(0.5) ** 2)) < 0)
    assert bound[-1] == pytest.approx(exp5.moment_constant(0.5) ** 2, rel=1e-6)


def test_exp5_wasserstein_of_shifted_samples_equals_shift():
    x = np.random.default_rng(0).normal(size=1000)
    assert exp5.wasserstein(x, x + 0.3, 2.0) == pytest.approx(0.3)


def test_exp6_window_levels_and_level_variances(kernel_small):
    l_a, l_b = exp6.window_levels(2.0, 1.0, 3.0)
    assert (l_a, l_b) == (2, 8)
    variance, _, error = exp6.level_variances(kernel_small, True, 4000)
    assert np.all(variance > 0)
    assert error[0] > error[-2] > error[-1] == 0.0


def test_exp7_drift_stage_step_count_is_sharp(kernel_small):
    strike = math.exp(-kernel_small.c_n)
    needed = exp7.necessary_drift_steps(kernel_small, strike)
    bound = exp7.drift_lower_bound(kernel_small, config.HORIZON / needed, config.B_DRIFT)
    assert bound <= strike * (1 + 1e-9)
    assert exp7.drift_lower_bound(kernel_small, config.HORIZON / (needed - 1), config.B_DRIFT) > strike


def test_exp7_shinozaki_state_negative_iff_condition_fails(monkeypatch):
    monkeypatch.setattr(config, "E7_C_VALUES", (3.0, 5.0))
    monkeypatch.setattr(config, "E7_STEP_COUNTS", (16,))
    for row in exp7.shinozaki_rows():
        assert row["negative"] == row["condition_C_gt_4b_over_nu2"]


def test_exp8_immigration_stays_in_admissible_band():
    for shape in ("constant", "sinusoidal"):
        values = exp8.immigration(0.2, shape, 64)
        assert np.all(values <= 0.2 + 1e-12)
        assert np.all(values >= 0.2 * (1 - config.E8_EPSILON) - 1e-12)


def test_exp8_subsolution_bounds_hold():
    for row in exp8.subsolution_rows():
        assert row["lower_violations"] == 0 and row["upper_violations"] == 0


def test_exp7_normalised_put_is_below_window_and_approaches_it():
    rows = exp7.put_convergence_rows((5.0, 12.0), (0.5,))
    for first, second in zip(rows[::2], rows[1::2]):
        assert 0.0 < first["put_over_window"] < second["put_over_window"] < 1.0
