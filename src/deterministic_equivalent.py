"""Deterministic equivalents of Theorem 1 / Proposition 1 (paper Section 3).

Population dictionary `pop` (shared by every experiment), with p features, p_star teacher features
and q outputs (q = 1 for scalar regression):
    Sigma (p,p) = E[phi phi^T]            Sigma_p (p,p) = E[phi mu_x^T]      Sigma_pp (p,p) = E[mu_x mu_x^T]
    Lambda_bar (p,p) = E[Lambda(Z)]       Sigma_star (p_star,p) = E[phi_star phi^T]
    Sigma_starstar (p_star,p_star) = E[phi_star phi_star^T]
    Gamma (p,q) = E[phi Y]                Gamma_mu (p,q) = E[mu_x Y]         EY2 (q,) = E[Y^2]
    theta_star (p_star,q)                 sigma2 (q,) label-noise variance
"""

import numpy as np
from scipy.linalg import solve

from src import config


def _trace_prod(a: np.ndarray, b: np.ndarray) -> float:
    """tr(a b) without forming the product."""
    return float(np.einsum("ij,ji->", a, b))


def solve_fixed_point(
    pop: dict[str, np.ndarray], n: int, alpha: float, lam: float
) -> tuple[np.ndarray, np.ndarray, int]:
    """Solve the 2x2 system B = W (I + (1/n) W A_bar(B) W)^{-1} W for B_{alpha,lambda} (paper eq. 11).

    A_bar = [[tr(Sigma R), tr(Sigma_p R)], [tr(Sigma_p R), tr(Sigma_pp R)]] with
    R = (Sigma_bar(B) + alpha Lambda_bar + lam I)^{-1} and Sigma_bar(B) = B11 Sigma + B12 (Sigma_p +
    Sigma_p^T) + B22 Sigma_pp. Returns (B, R_bar, iterations).
    """
    p = pop["Sigma"].shape[0]
    w = np.diag([np.sqrt(1 - alpha), np.sqrt(alpha)])
    b = np.diag([1 - alpha, alpha])
    sig, sigp, sigpp = pop["Sigma"], pop["Sigma_p"], pop["Sigma_pp"]
    eye = np.eye(p)
    for it in range(1, config.FP_MAX_ITER + 1):
        sigma_bar = b[0, 0] * sig + b[0, 1] * sigp + b[1, 0] * sigp.T + b[1, 1] * sigpp
        r_bar = solve(sigma_bar + alpha * pop["Lambda_bar"] + lam * eye, eye, assume_a="sym")
        a_bar = np.array(
            [[_trace_prod(sig, r_bar), _trace_prod(sigp, r_bar)],
             [_trace_prod(sigp.T, r_bar), _trace_prod(sigpp, r_bar)]]
        )
        b_new = w @ np.linalg.inv(np.eye(2) + w @ a_bar @ w / n) @ w
        err = float(np.max(np.abs(b_new - b)))
        b = (1 - config.FP_DAMPING) * b + config.FP_DAMPING * b_new
        if err < config.FP_TOL:
            break
    else:
        raise RuntimeError(f"fixed point did not converge (alpha={alpha}, lambda={lam}, n={n}, err={err})")
    sigma_bar = b[0, 0] * sig + b[0, 1] * sigp + b[1, 0] * sigp.T + b[1, 1] * sigpp
    r_bar = solve(sigma_bar + alpha * pop["Lambda_bar"] + lam * eye, eye, assume_a="sym")
    return b, r_bar, it


def deterministic_equivalent(pop: dict[str, np.ndarray], n: int, alpha: float, lam: float) -> dict[str, np.ndarray]:
    """Deterministic equivalents theta_bar, xi_bar, chi_bar, G_bar, bias2_bar, V_bar (Theorem 1, Prop. 1).

    Returns arrays of shape (q,) for the scalar quantities and (p, q) for theta_bar, plus B, D.
    Follows the paper's definitions: D = (1/n) B C_bar B (eq. 12), Sigma_bar' and Gamma_bar' with D,
    gamma_bar = (sum of D entries) E[Y^2] (label-preserving: mu_y = Y), theta_bar = R_bar Gamma_bar.
    """
    assert n > 0 and 0.0 <= alpha <= 1.0 and lam > 0
    sig, sigp, sigpp = pop["Sigma"], pop["Sigma_p"], pop["Sigma_pp"]
    b, r_bar, iters = solve_fixed_point(pop, n, alpha, lam)
    sr = sig @ r_bar
    spr = sigp @ r_bar
    sppr = sigpp @ r_bar
    c_bar = np.array(
        [[_trace_prod(sr, sr), _trace_prod(spr, sr)],
         [_trace_prod(spr, sr), _trace_prod(sppr, sr)]]
    )
    d = b @ c_bar @ b / n
    sigma_bar_prime = d[0, 0] * sig + d[0, 1] * sigp + d[1, 0] * sigp.T + d[1, 1] * sigpp
    gamma_bar = (b[0, 0] + b[0, 1]) * pop["Gamma"] + (b[1, 0] + b[1, 1]) * pop["Gamma_mu"]
    gamma_bar_prime = (d[0, 0] + d[0, 1]) * pop["Gamma"] + (d[1, 0] + d[1, 1]) * pop["Gamma_mu"]
    gamma_scalar = d.sum() * pop["EY2"]
    theta_bar = r_bar @ gamma_bar

    ts = pop["theta_star"]
    xi_bar = np.einsum("pq,pq->q", ts, pop["Sigma_star"] @ theta_bar)
    quad = np.einsum("pq,pq->q", theta_bar, (sigma_bar_prime + sig) @ theta_bar)
    cross = np.einsum("pq,pq->q", gamma_bar_prime, theta_bar)
    chi_bar = quad - 2 * cross + gamma_scalar
    tst = np.einsum("pq,pq->q", ts, pop["Sigma_starstar"] @ ts)
    g_bar = chi_bar - 2 * xi_bar + tst + pop["sigma2"]
    bias2_bar = np.einsum("pq,pq->q", theta_bar, sig @ theta_bar) + tst - 2 * xi_bar
    return {
        "theta_bar": theta_bar, "xi_bar": xi_bar, "chi_bar": chi_bar, "G_bar": g_bar,
        "bias2_bar": bias2_bar, "V_bar": g_bar - bias2_bar, "B": b, "D": d, "iterations": iters,
    }
