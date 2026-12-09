"""MNIST inpainting experiments (paper Section 4.2): augmentation statistics, population moments and
the empirical subsample sweep shared by the identity (Figure 4) and random-feature (Figure 5) maps."""

from typing import Callable

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.augmentation import mc_augmentation_stats
from src.bias_variance import empirical_bias_variance
from src.deterministic_equivalent import deterministic_equivalent
from src.estimator import SuffStats, fit_augmented_ridge
from src.population import population_from_samples

BatchStatsFn = Callable[[np.ndarray, np.random.Generator], tuple[np.ndarray, np.ndarray, np.ndarray]]


def identity_scheme_stats(scheme: str) -> BatchStatsFn:
    """Closed-form statistics for phi = id (paper Section 4.2 and Appendix examples).

    noise:      tau(x) = x + s eta            mu = x,   Lambda = s^2 I
    mask:       tau(x) = m x, P(m=1) = q      mu = q x, Lambda = q(1-q) Diag(x^2)
    saltpepper: tau(x) = m x + (1-m) xi       mu = q x, Lambda = q(1-q) Diag(x^2) + (1-q) s^2 I
    Returns a function (x_batch, rng) -> (features, mu, sum of the batch's Lambda matrices).
    """
    q, s2 = config.AUG_KEEP_Q, config.AUG_SIGMA**2
    assert scheme in config.SCHEMES

    def fn(x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b, d = x.shape
        x64 = x.astype(np.float64)
        if scheme == "noise":
            mu, diag = x, np.full(d, b * s2)
        elif scheme == "mask":
            mu, diag = q * x, q * (1 - q) * (x64**2).sum(axis=0)
        else:
            mu, diag = q * x, q * (1 - q) * (x64**2).sum(axis=0) + b * (1 - q) * s2
        return x, mu, np.diag(diag)

    return fn


def augment_inputs(scheme: str, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample tau_x(x) of the three label-preserving schemes (Section 4.2)."""
    q, s = config.AUG_KEEP_Q, np.float32(config.AUG_SIGMA)
    if scheme == "noise":
        return x + s * rng.standard_normal(x.shape, dtype=np.float32)
    keep = rng.random(x.shape, dtype=np.float32) < q
    if scheme == "mask":
        return np.where(keep, x, np.float32(0.0))
    if scheme == "saltpepper":
        return np.where(keep, x, s * rng.standard_normal(x.shape, dtype=np.float32))
    raise ValueError(scheme)


def monte_carlo_scheme_stats(scheme: str, feature_fn: Callable[[np.ndarray], np.ndarray], m_draws: int) -> BatchStatsFn:
    """Monte-Carlo statistics mu_x, Lambda of phi(tau_x(x)) for a nonlinear feature map (Section 4.2)."""

    def fn(x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        feats = feature_fn(x)
        mu, lam_sum = mc_augmentation_stats(feature_fn, lambda a, r: augment_inputs(scheme, a, r), x, m_draws, rng)
        return feats, mu, lam_sum

    return fn


def estimate_inpainting_population(
    x: np.ndarray, y: np.ndarray, stats_fn: BatchStatsFn, rng: np.random.Generator, batch: int = 500
) -> dict[str, np.ndarray]:
    """Population moments from the full training set (Section 4.2 / Step 3), see `population_from_samples`."""
    feats_all, mu_all = [], []
    lam_total = np.zeros((0, 0))
    for i in range(0, x.shape[0], batch):
        f, mu, lam_sum = stats_fn(x[i : i + batch], rng)
        feats_all.append(f.astype(np.float32))
        mu_all.append(mu.astype(np.float32))
        lam_total = lam_sum.copy() if lam_total.size == 0 else lam_total + lam_sum
    feats, mu = np.concatenate(feats_all), np.concatenate(mu_all)
    return population_from_samples(feats, mu, lam_total / x.shape[0], y)


def empirical_sweep(
    pop: dict[str, np.ndarray],
    x_train: np.ndarray,
    y_train: np.ndarray,
    f_test: np.ndarray,
    y_test: np.ndarray,
    stats_fn: BatchStatsFn,
    sizes: list[int],
    alphas: list[float],
    lam: float,
    reps: int,
    seed: int,
    batch: int = 250,
) -> dict[tuple[int, float], dict[str, np.ndarray]]:
    """Empirical output-wise error, bias^2 and variance over `reps` random subsamples (Section 4.2 / Step 4).

    Each repetition permutes the training set; the subsample of size n is the first n images, so the
    sizes are nested. The test error G^(j) is the mean squared error on the held-out set; G_pop^(j) is
    the same risk evaluated with the population moments (eq. 14 with phi_star = phi).
    Returns {(n, alpha): {"G", "G_std", "bias2", "V", "G_pop", "bias2_pop_check"...}} with arrays of shape (q,).
    """
    assert sizes == sorted(sizes) and sizes[-1] <= x_train.shape[0]
    q_out = y_train.shape[1]
    rng = np.random.default_rng(seed)
    thetas = np.zeros((reps, len(sizes), len(alphas), pop["Sigma"].shape[0], q_out))
    g_test = np.zeros((reps, len(sizes), len(alphas), q_out))
    g_pop = np.zeros_like(g_test)
    ts = pop["theta_star"]
    tst = np.einsum("pq,pq->q", ts, pop["Sigma_starstar"] @ ts)
    for r in range(reps):
        perm = rng.permutation(x_train.shape[0])
        stats = SuffStats(pop["Sigma"].shape[0], q_out)
        for i, n in enumerate(sizes):
            while stats.count < n:
                idx = perm[stats.count : min(stats.count + batch, n)]
                f, mu, lam_sum = stats_fn(x_train[idx], rng)
                stats.add(f, mu, lam_sum, y_train[idx])
            snap = stats.snapshot()
            for j, a in enumerate(alphas):
                theta = fit_augmented_ridge(snap, a, lam)
                thetas[r, i, j] = theta
                resid = f_test.astype(np.float64) @ theta - y_test
                g_test[r, i, j] = (resid**2).mean(axis=0)
                chi = np.einsum("pq,pq->q", theta, pop["Sigma"] @ theta)
                xi = np.einsum("pq,pq->q", ts, pop["Sigma_star"] @ theta)
                g_pop[r, i, j] = chi - 2 * xi + tst + pop["sigma2"]
    out: dict[tuple[int, float], dict[str, np.ndarray]] = {}
    for i, n in enumerate(sizes):
        for j, a in enumerate(alphas):
            emp = empirical_bias_variance(pop, thetas[:, i, j], g_test[:, i, j])
            emp_pop = empirical_bias_variance(pop, thetas[:, i, j], g_pop[:, i, j])
            emp["G_pop"], emp["V_pop"] = emp_pop["G"], emp_pop["V"]
            emp["G_rep_mean"] = g_test[:, i, j].mean(axis=1)  # output-averaged G per repetition
            out[(n, a)] = emp
    return out


def sweep_table(
    pop: dict[str, np.ndarray],
    emp: dict[tuple[int, float], dict[str, np.ndarray]],
    ratios: list[float],
    sizes: list[int],
    alphas: list[float],
    lam: float,
    scheme: str,
) -> pd.DataFrame:
    """Output-averaged empirical vs deterministic-equivalent error, bias^2 and variance (Section 4.2).

    Averages over the q output coordinates; `ratio` is the requested aspect ratio and `ratio_achieved`
    the one realised by the subsample size n.
    """
    d = pop["Sigma"].shape[0]
    rows = []
    for ratio, n in zip(ratios, sizes):
        for a in alphas:
            e = emp[(n, a)]
            de = deterministic_equivalent(pop, n, a, lam)
            rows.append({
                "scheme": scheme, "ratio": ratio, "ratio_achieved": d / n, "n": n, "alpha": a,
                "G_emp": e["G"].mean(), "G_emp_std": float(e["G_rep_mean"].std(ddof=1)),
                "G_pop_emp": e["G_pop"].mean(), "G_bar": de["G_bar"].mean(),
                "bias2_emp": e["bias2"].mean(), "bias2_bar": de["bias2_bar"].mean(),
                "V_emp": e["V"].mean(), "V_bar": de["V_bar"].mean(),
                "sigma2": float(np.mean(pop["sigma2"])),
            })
    df = pd.DataFrame(rows)
    # Convention with the irreducible error sigma^2 counted in the bias (E[G] = bias^2 + V, V -> 0 for large n)
    for k in ("bias2_emp", "bias2_bar"):
        df[k.replace("bias2", "bias2_incl_sigma2")] = df[k] + df["sigma2"]
    for k in ("V_emp", "V_bar"):
        df[k.replace("V", "V_excl_sigma2")] = df[k] - df["sigma2"]
    return df


def plot_sweep(df: pd.DataFrame, title: str, path: Path) -> None:
    """Rows: schemes; columns: error, bias^2, variance vs aspect ratio; solid = empirical, dashed = equivalent."""
    schemes = list(dict.fromkeys(df["scheme"]))
    fig, axes = plt.subplots(len(schemes), 3, figsize=(15, 3.8 * len(schemes)), squeeze=False)
    for r, scheme in enumerate(schemes):
        for c, (k, name) in enumerate([("G", "test error"), ("bias2", r"bias$^2$"), ("V", "variance")]):
            ax = axes[r, c]
            for a, col in zip(sorted(df["alpha"].unique()), ["C0", "C1", "C2", "C3"]):
                sub = df[(df["scheme"] == scheme) & (df["alpha"] == a)].sort_values("ratio")
                ax.plot(sub["ratio"], sub[f"{k}_emp"], "-o", ms=3, color=col, label=fr"empirical $\alpha$={a}")
                ax.plot(sub["ratio"], sub[f"{k}_bar"], "--", color=col, label=fr"equivalent $\alpha$={a}")
                if k == "G":
                    m, s = sub["G_emp"].values, sub["G_emp_std"].values
                    ax.fill_between(sub["ratio"], m - s, m + s, color=col, alpha=0.2)
            ax.set_xscale("log")
            ax.set_xlabel("aspect ratio")
            ax.set_ylabel(name)
            ax.set_title(f"{scheme}: {name}")
    axes[0, 0].legend(fontsize=6)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
