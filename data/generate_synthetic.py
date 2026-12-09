"""Synthetic data of the misspecified Gaussian random-feature problem (paper Section 4.1)."""

import numpy as np
from scipy.stats import ortho_group

from src import config
from src.augmentation import salt_and_pepper
from src.mlp import init_mlp, mlp_forward

Problem = dict[str, object]


def build_problem(seed: int = config.SEED_SETUP) -> Problem:
    """Draw Q (Haar on O(d)), the frozen teacher/student MLPs and theta_star = 1/sqrt(p_star).

    Sigma_X = Q Diag(k^{-exponent}) Q^T; `sqrt_cov` maps i.i.d. N(0,1) rows to N(0, Sigma_X) rows.
    """
    rng = np.random.default_rng(seed)
    d, p = config.D_IN, config.P_FEAT
    q_mat = ortho_group.rvs(d, random_state=rng)
    eig = np.arange(1, d + 1, dtype=np.float64) ** (-config.SPECTRUM_EXPONENT)
    sqrt_cov = (np.sqrt(eig)[:, None] * q_mat.T).astype(np.float32)
    teacher = init_mlp([d, *config.TEACHER_HIDDEN, p], rng)
    student = init_mlp([d, *config.STUDENT_HIDDEN, p], rng)
    return {
        "eigenvalues": eig,
        "sqrt_cov": sqrt_cov,
        "teacher": teacher,
        "student": student,
        "theta_star": np.full(p, 1.0 / np.sqrt(p)),
    }


def sample_covariates(problem: Problem, n: int, rng: np.random.Generator) -> np.ndarray:
    """n i.i.d. covariates X ~ N(0, Sigma_X), shape (n, d), float32."""
    z = rng.standard_normal((n, config.D_IN), dtype=np.float32)
    return z @ problem["sqrt_cov"]


def student_features(problem: Problem, x: np.ndarray) -> np.ndarray:
    """phi(x): frozen student MLP, shape (n, p)."""
    return mlp_forward(problem["student"], x, config.MLP_ACTIVATION)


def teacher_features(problem: Problem, x: np.ndarray) -> np.ndarray:
    """phi_star(x): frozen teacher MLP, shape (n, p_star)."""
    return mlp_forward(problem["teacher"], x, config.MLP_ACTIVATION)


def sample_labels(problem: Problem, feats_star: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Y = theta_star^T phi_star(X) + eps, eps ~ N(0, LABEL_NOISE_VAR); shape (n, 1)."""
    clean = feats_star.astype(np.float64) @ problem["theta_star"]
    noise = rng.standard_normal(clean.shape[0]) * np.sqrt(config.LABEL_NOISE_VAR)
    return (clean + noise).reshape(-1, 1)


def augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Salt-and-pepper augmentation tau_X (labels are preserved)."""
    return salt_and_pepper(x, rng, config.MASK_KEEP_PROB, config.AUG_NOISE_VAR)
