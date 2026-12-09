"""Augmented ridge estimator theta_hat_{alpha,lambda} = R_{alpha,lambda} H_alpha (paper eqs. 7-9).

Everything is expressed through sums over samples, so that statistics of nested subsets
(first n_1 < n_2 < ... samples) can be read off from one pass over the data.
"""

import numpy as np
from scipy.linalg import solve


class SuffStats:
    """Running sums of F F^T, mu mu^T, sum_i Lambda(Z_i), F Y^T and mu Y^T over samples."""

    def __init__(self, p: int, q: int) -> None:
        self.p, self.q, self.count = p, q, 0
        self.ff = np.zeros((p, p))
        self.mm = np.zeros((p, p))
        self.lam = np.zeros((p, p))
        self.fy = np.zeros((p, q))
        self.my = np.zeros((p, q))

    def add(self, feats: np.ndarray, mu: np.ndarray, lam_sum: np.ndarray, y: np.ndarray) -> None:
        """Add a batch: feats, mu of shape (b, p); lam_sum = sum of the batch's Lambda(z_i); y (b, q)."""
        assert feats.shape == mu.shape and feats.shape[1] == self.p and y.shape == (feats.shape[0], self.q)
        self.ff += (feats.T @ feats).astype(np.float64)
        self.mm += (mu.T @ mu).astype(np.float64)
        self.lam += lam_sum
        self.fy += feats.T.astype(np.float64) @ y.astype(np.float64)
        self.my += mu.T.astype(np.float64) @ y.astype(np.float64)
        self.count += feats.shape[0]

    def snapshot(self) -> dict[str, np.ndarray]:
        """Normalised statistics of the samples seen so far: C, C', Lambda(Z), H, H' (paper eq. 8)."""
        n = float(self.count)
        assert n > 0
        return {
            "n": self.count,
            "C": self.ff / n,
            "Cp": self.mm / n,
            "Lam": self.lam / n,
            "H": self.fy / n,
            "Hp": self.my / n,
        }


def fit_augmented_ridge(stats: dict[str, np.ndarray], alpha: float, lam: float) -> np.ndarray:
    """theta_hat = R_{alpha,lambda} H_alpha with label-preserving augmentation (Omega = 0).

    R = ((1-alpha) C + alpha C' + alpha Lambda(Z) + lam I)^{-1}, H_alpha = (1-alpha) H + alpha H'.
    Returns an array of shape (p, q); the resolvent is applied by a linear solve.
    """
    assert 0.0 <= alpha <= 1.0 and lam > 0.0
    p = stats["C"].shape[0]
    mat = (1 - alpha) * stats["C"] + alpha * (stats["Cp"] + stats["Lam"]) + lam * np.eye(p)
    rhs = (1 - alpha) * stats["H"] + alpha * stats["Hp"]
    return solve(mat, rhs, assume_a="pos")


def quadratic_error_terms(pop: dict[str, np.ndarray], theta_hat: np.ndarray) -> dict[str, np.ndarray]:
    """chi_hat, xi_hat and G of eq. (14) for each output column of theta_hat (shape (p, q)).

    chi = theta^T Sigma theta, xi = theta_star^T Sigma_star theta,
    G = chi - 2 xi + theta_star^T Sigma_starstar theta_star + sigma^2.
    """
    ts = pop["theta_star"]
    chi = np.einsum("pq,pq->q", theta_hat, pop["Sigma"] @ theta_hat)
    xi = np.einsum("pq,pq->q", ts, pop["Sigma_star"] @ theta_hat)
    tst = np.einsum("pq,pq->q", ts, pop["Sigma_starstar"] @ ts)
    return {"chi": chi, "xi": xi, "G": chi - 2 * xi + tst + pop["sigma2"]}
