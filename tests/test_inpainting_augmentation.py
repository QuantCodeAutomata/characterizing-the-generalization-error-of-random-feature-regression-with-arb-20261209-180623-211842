"""Tests of the augmentation statistics, frozen MLPs and the large-sample behaviour of the equivalents."""

import numpy as np
import pytest

from src import config
from src import inpainting as ip
from src.deterministic_equivalent import deterministic_equivalent
from src.mlp import init_mlp, mlp_forward


@pytest.mark.parametrize("scheme", config.SCHEMES)
def test_closed_form_stats_match_sampled_augmentation(scheme):
    rng = np.random.default_rng(0)
    x = rng.random((1, 6)).astype(np.float32)
    draws = np.stack([ip.augment_inputs(scheme, x, rng)[0] for _ in range(60000)])
    _, mu, lam_sum = ip.identity_scheme_stats(scheme)(x, rng)
    np.testing.assert_allclose(draws.mean(axis=0), mu[0], atol=0.01)
    np.testing.assert_allclose(np.cov(draws.T), lam_sum, atol=0.01)


def test_mlp_is_deterministic_and_has_requested_output_dim():
    layers = init_mlp([10, 7, 5], np.random.default_rng(3))
    x = np.random.default_rng(4).standard_normal((4, 10))
    out = mlp_forward(layers, x, "tanh")
    assert out.shape == (4, 5)
    np.testing.assert_array_equal(out, mlp_forward(layers, x, "tanh"))


def test_unknown_activation_raises():
    with pytest.raises(ValueError):
        mlp_forward(init_mlp([3, 2], np.random.default_rng(0)), np.zeros((1, 3)), "gelu")


def test_variance_equivalent_vanishes_as_n_grows(linear_problem):
    pop, _, _, _ = linear_problem
    small = deterministic_equivalent(pop, 50, 0.5, 0.1)
    large = deterministic_equivalent(pop, 10**7, 0.5, 0.1)
    # V_bar contains the label noise sigma^2 plus the estimator variance; the latter vanishes as n -> inf
    assert np.all(large["V_bar"] <= small["V_bar"])
    np.testing.assert_allclose(large["V_bar"], pop["sigma2"], atol=1e-3)
