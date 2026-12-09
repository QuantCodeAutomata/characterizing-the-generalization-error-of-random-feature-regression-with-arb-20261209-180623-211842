"""Monte-Carlo estimation of the augmentation statistics mu_x(z) and Lambda(z) (paper Section 2).

For a label-preserving scheme (tau_Y(x, y) = y) one has mu_y(z) = y and Omega(z) = 0, so only the
feature-side statistics mu_x(z) = E[phi(tau_X(z, eta))] and Lambda(z) = Cov[phi(tau_X(z, eta))]
are needed.
"""

from typing import Callable

import numpy as np

FeatureFn = Callable[[np.ndarray], np.ndarray]
AugmentFn = Callable[[np.ndarray, np.random.Generator], np.ndarray]


def salt_and_pepper(x: np.ndarray, rng: np.random.Generator, keep_prob: float, noise_var: float) -> np.ndarray:
    """tau_X(x) = m * x + (1 - m) * eta with m_i ~ Bernoulli(keep_prob), eta ~ N(0, noise_var I)."""
    assert 0.0 <= keep_prob <= 1.0 and noise_var >= 0.0
    keep = rng.random(x.shape, dtype=np.float32) < keep_prob
    eta = rng.standard_normal(x.shape, dtype=np.float32) * np.float32(np.sqrt(noise_var))
    return np.where(keep, x, eta)


def mc_augmentation_stats(
    feature_fn: FeatureFn, augment_fn: AugmentFn, x: np.ndarray, n_draws: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample Monte-Carlo estimates over `n_draws` augmentations of every row of `x`.

    Returns (mu, lam_sum): mu[i] = mean_k phi(tau(x_i, eta_k)) with shape (b, p), and
    lam_sum = sum_i Lambda_hat(x_i) with shape (p, p), where Lambda_hat is the unbiased empirical
    covariance of the n_draws augmented feature vectors.
    """
    assert n_draws >= 2
    b = x.shape[0]
    aug = augment_fn(np.repeat(x, n_draws, axis=0), rng)
    feats = feature_fn(aug)
    p = feats.shape[1]
    feats = feats.reshape(b, n_draws, p)
    mu = feats.mean(axis=1)
    centred = (feats - mu[:, None, :]).reshape(b * n_draws, p)
    lam_sum = (centred.T @ centred).astype(np.float64) / (n_draws - 1)
    return mu, lam_sum
