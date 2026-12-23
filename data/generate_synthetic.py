"""Synthetic inputs of the experiments: the Brownian increments driving every simulated path.

The experiments are Monte Carlo studies, so the Gaussian increments are their only input data.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def brownian_increment(sqrt_dt: float) -> float:
    """One increment B_{t+dt} - B_t ~ N(0, dt) from the random stream of the calling compiled loop."""
    return sqrt_dt * np.random.standard_normal()


def brownian_increments(rng: np.random.Generator, shape: int | tuple[int, ...], dt: float) -> np.ndarray:
    """Independent N(0, dt) increments of the given ``shape`` drawn from ``rng``."""
    assert dt >= 0, "the time step must be non-negative"
    return np.sqrt(dt) * rng.standard_normal(shape)
