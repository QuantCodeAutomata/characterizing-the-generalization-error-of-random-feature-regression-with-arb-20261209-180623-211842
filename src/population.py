"""Population moments entering the deterministic equivalents (paper Section 3), estimated by Monte-Carlo."""

import numpy as np


def _sym(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + a.T)


class PopulationAccumulator:
    """Streaming sums over N fresh samples for the synthetic misspecified problem (Section 4.1).

    Per batch it receives student features F = phi(X), teacher features F_star = phi_star(X), the
    Monte-Carlo means mu = mu_x(Z) and the sum of the batch's Lambda(Z_i).
    """

    def __init__(self, p: int, p_star: int) -> None:
        self.count = 0
        self.ff = np.zeros((p, p))
        self.fm = np.zeros((p, p))
        self.mm = np.zeros((p, p))
        self.lam = np.zeros((p, p))
        self.sf = np.zeros((p_star, p))
        self.ss = np.zeros((p_star, p_star))
        self.ms = np.zeros((p, p_star))

    def add(self, feats: np.ndarray, feats_star: np.ndarray, mu: np.ndarray, lam_sum: np.ndarray) -> None:
        self.ff += (feats.T @ feats).astype(np.float64)
        self.fm += (feats.T @ mu).astype(np.float64)
        self.mm += (mu.T @ mu).astype(np.float64)
        self.lam += lam_sum
        self.sf += (feats_star.T @ feats).astype(np.float64)
        self.ss += (feats_star.T @ feats_star).astype(np.float64)
        self.ms += (mu.T @ feats_star).astype(np.float64)
        self.count += feats.shape[0]

    def finalize(self, theta_star: np.ndarray, sigma2: float) -> dict[str, np.ndarray]:
        """Population dictionary for Y = theta_star^T phi_star(X) + eps, Var(eps) = sigma2.

        Gamma = E[phi Y], Gamma_mu = E[mu_x Y] and E[Y^2] are taken in expectation over the label
        noise (independent of X): Gamma = Sigma_star^T theta_star, Gamma_mu = E[mu phi_star^T] theta_star.
        """
        n = float(self.count)
        ts = theta_star.reshape(-1, 1)
        sigma_star_star = _sym(self.ss / n)
        return {
            "Sigma": _sym(self.ff / n),
            "Sigma_p": self.fm / n,
            "Sigma_pp": _sym(self.mm / n),
            "Lambda_bar": _sym(self.lam / n),
            "Sigma_star": self.sf / n,
            "Sigma_starstar": sigma_star_star,
            "Gamma": (self.sf / n).T @ ts,
            "Gamma_mu": (self.ms / n) @ ts,
            "EY2": np.array([float(ts[:, 0] @ sigma_star_star @ ts[:, 0]) + sigma2]),
            "theta_star": ts,
            "sigma2": np.array([sigma2]),
        }


def population_from_samples(
    feats: np.ndarray, mu: np.ndarray, lam_mean: np.ndarray, y: np.ndarray, rcond: float = 1e-10
) -> dict[str, np.ndarray]:
    """Population moments of an empirical distribution (MNIST inpainting, Section 4.2).

    feats, mu: (N, p) features and augmentation means; lam_mean: (p, p) mean of Lambda(Z_i); y: (N, q).
    Ground-truth convention (not specified in the paper): phi_star = phi and theta_star^(j) = pinv(Sigma)
    Gamma^(j), the population least-squares coefficients, so Sigma_star = Sigma_starstar = Sigma and
    sigma_j^2 = E[Y_j^2] - theta_star^(j)^T Sigma theta_star^(j).
    """
    n = feats.shape[0]
    f = feats.astype(np.float64)
    m = mu.astype(np.float64)
    yy = y.astype(np.float64)
    sigma = _sym(f.T @ f / n)
    gamma = f.T @ yy / n
    theta_star = np.linalg.pinv(sigma, rcond=rcond, hermitian=True) @ gamma
    ey2 = (yy**2).mean(axis=0)
    sigma2 = ey2 - np.einsum("pq,pq->q", theta_star, sigma @ theta_star)
    assert np.all(sigma2 > -1e-9), "negative residual variance"
    return {
        "Sigma": sigma,
        "Sigma_p": f.T @ m / n,
        "Sigma_pp": _sym(m.T @ m / n),
        "Lambda_bar": _sym(lam_mean),
        "Sigma_star": sigma,
        "Sigma_starstar": sigma,
        "Gamma": gamma,
        "Gamma_mu": m.T @ yy / n,
        "EY2": ey2,
        "theta_star": theta_star,
        "sigma2": np.maximum(sigma2, 0.0),
    }
