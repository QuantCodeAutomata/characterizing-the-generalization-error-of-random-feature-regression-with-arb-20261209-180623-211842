"""Empirical bias-variance decomposition of the generalisation error (paper Section 4)."""

import numpy as np


def bias2_from_mean_theta(pop: dict[str, np.ndarray], theta_mean: np.ndarray) -> np.ndarray:
    """bias^2 = E[theta]^T Sigma E[theta] + theta_star^T Sigma_starstar theta_star - 2 theta_star^T Sigma_star E[theta].

    `theta_mean` has shape (p, q); returns shape (q,). Label noise sigma^2 is not included.
    """
    ts = pop["theta_star"]
    return (
        np.einsum("pq,pq->q", theta_mean, pop["Sigma"] @ theta_mean)
        + np.einsum("pq,pq->q", ts, pop["Sigma_starstar"] @ ts)
        - 2 * np.einsum("pq,pq->q", ts, pop["Sigma_star"] @ theta_mean)
    )


def empirical_bias_variance(
    pop: dict[str, np.ndarray], thetas: np.ndarray, g_values: np.ndarray
) -> dict[str, np.ndarray]:
    """bias^2 from the average of R estimates `thetas` (R, p, q) and V = E[G] - bias^2.

    `g_values` has shape (R, q). Returns E[G], std[G], bias^2 and V, each of shape (q,).
    """
    assert thetas.shape[0] == g_values.shape[0] >= 2
    bias2 = bias2_from_mean_theta(pop, thetas.mean(axis=0))
    g_mean = g_values.mean(axis=0)
    return {"G": g_mean, "G_std": g_values.std(axis=0, ddof=1), "bias2": bias2, "V": g_mean - bias2}
