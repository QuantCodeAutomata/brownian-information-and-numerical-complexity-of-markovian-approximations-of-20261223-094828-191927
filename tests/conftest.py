"""Shared fixtures: small kernels of the synthetic experiments."""

import pytest

from src import config
from src.kernel import Kernel, build_kernel


@pytest.fixture(scope="session")
def kernel_small() -> Kernel:
    """alpha = 0.25, C_n = 3."""
    return build_kernel(0.25, 3.0, config.KERNEL_DELTA, config.KERNEL_LAMBDA_MIN)


@pytest.fixture(scope="session")
def kernel_rough() -> Kernel:
    """alpha = 0.40, C_n = 2."""
    return build_kernel(0.40, 2.0, config.KERNEL_DELTA, config.KERNEL_LAMBDA_MIN)
