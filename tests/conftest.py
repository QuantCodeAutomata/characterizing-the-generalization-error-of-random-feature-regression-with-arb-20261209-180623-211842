"""Shared fixtures: small synthetic identity-feature problems (generated here, not in data/)."""

import numpy as np
import pytest

from src.population import population_from_samples


def make_linear_problem(p: int = 20, q: int = 2, n_pop: int = 200000, noise_s: float = 0.5, seed: int = 0):
    """x ~ N(0, diag(1/k)); y = x^T B + noise; noise-injection augmentation (mu = x, Lambda = s^2 I)."""
    rng = np.random.default_rng(seed)
    spec = 1.0 / np.arange(1, p + 1)
    beta = rng.standard_normal((p, q))
    x = rng.standard_normal((n_pop, p)) * np.sqrt(spec)
    y = x @ beta + 0.5 * rng.standard_normal((n_pop, q))
    pop = population_from_samples(x, x, noise_s**2 * np.eye(p), y)
    return pop, spec, beta, noise_s


@pytest.fixture(scope="session")
def linear_problem():
    return make_linear_problem()


def pytest_configure(config):
    config.addinivalue_line("markers", "market_data: tests that need market-data API keys")
