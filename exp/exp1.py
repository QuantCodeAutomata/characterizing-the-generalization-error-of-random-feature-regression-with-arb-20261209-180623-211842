"""Experiment 1 (paper Figure 1): finite-sample accuracy of the deterministic equivalents of
G, xi and chi over the ridge parameter lambda and the augmentation strength alpha.

Run: python -m exp.exp1 [--full]
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import generate_synthetic as gs
from src import config, synthetic_pipeline as sp
from src.deterministic_equivalent import deterministic_equivalent
from src.estimator import fit_augmented_ridge, quadratic_error_terms

RESULTS = Path(__file__).resolve().parents[1] / "results"


def direct_test_mse(problem: gs.Problem, theta: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    """Held-out mean squared error E[(phi(X)^T theta - Y)^2] on a fresh clean test set."""
    pred = gs.student_features(problem, x).astype(np.float64) @ theta[:, 0]
    return float(np.mean((pred - y[:, 0]) ** 2))


def run(full: bool) -> pd.DataFrame:
    reps = config.EXP1_REPS_FULL if full else config.EXP1_REPS_RUN
    n_pop = config.N_POP_FULL if full else config.N_POP_RUN
    m_draws = config.M_AUG_FULL if full else config.M_AUG_RUN
    n = config.EXP1_N_TRAIN
    lambdas, alphas = config.EXP1_LAMBDA_CURVE, config.EXP1_ALPHAS
    print(f"exp1: n={n} p={config.P_FEAT} R={reps} N_pop={n_pop} M={m_draws}", flush=True)
    problem = gs.build_problem()
    t0 = time.time()
    pop = sp.estimate_population(problem, n_pop, m_draws)
    print(f"population ready in {time.time() - t0:.0f}s; theta*^T Sigma** theta* = "
          f"{float(pop['theta_star'][:, 0] @ pop['Sigma_starstar'] @ pop['theta_star'][:, 0]):.5f}", flush=True)

    g = np.zeros((reps, len(alphas), len(lambdas)))
    xi, chi = np.zeros_like(g), np.zeros_like(g)
    g_direct = np.full((len(alphas), len(lambdas)), np.nan)
    rng_test = np.random.default_rng(config.SEED_POP + 1000)
    x_test = gs.sample_covariates(problem, config.EXP1_N_TEST, rng_test)
    y_test = gs.sample_labels(problem, gs.teacher_features(problem, x_test), rng_test)
    for r in range(reps):
        stats = sp.stream_training_stats(problem, [n], m_draws, config.SEED_TRAIN + r)[0]
        for i, a in enumerate(alphas):
            for j, lam in enumerate(lambdas):
                theta = fit_augmented_ridge(stats, a, lam)
                terms = quadratic_error_terms(pop, theta)
                g[r, i, j], xi[r, i, j], chi[r, i, j] = terms["G"][0], terms["xi"][0], terms["chi"][0]
                if r == 0:
                    g_direct[i, j] = direct_test_mse(problem, theta, x_test, y_test)
        print(f"  repetition {r + 1}/{reps} done ({time.time() - t0:.0f}s)", flush=True)

    rows = []
    for i, a in enumerate(alphas):
        for j, lam in enumerate(lambdas):
            de = deterministic_equivalent(pop, n, a, lam)
            rows.append({
                "alpha": a, "lambda": lam,
                "G_emp": g[:, i, j].mean(), "G_std": g[:, i, j].std(ddof=1), "G_bar": de["G_bar"][0],
                "xi_emp": xi[:, i, j].mean(), "xi_std": xi[:, i, j].std(ddof=1), "xi_bar": de["xi_bar"][0],
                "chi_emp": chi[:, i, j].mean(), "chi_std": chi[:, i, j].std(ddof=1), "chi_bar": de["chi_bar"][0],
                "G_test_rep0": g_direct[i, j], "G_eq14_rep0": g[0, i, j],
            })
    df = pd.DataFrame(rows)
    for k in ("G", "xi", "chi"):
        df[f"{k}_absdev"] = (df[f"{k}_emp"] - df[f"{k}_bar"]).abs()
    df["G_reldev"] = df["G_absdev"] / df["G_emp"].abs()
    df.to_csv(RESULTS / "exp1_metrics.csv", index=False)
    summarize(df, reps, n_pop, m_draws, n)
    plot(df)
    return df


def summarize(df: pd.DataFrame, reps: int, n_pop: int, m_draws: int, n: int) -> None:
    """Aggregate checks of the paper's claims, saved as JSON."""
    tab = df[df["lambda"].isin(config.EXP1_LAMBDA_TABLE)]
    base = df[df["alpha"] == 0.0].set_index("lambda")["G_emp"]
    improve = {}
    for lam in [1e-2, 1e-1, 1.0]:
        sub = df[(df["lambda"] == lam) & (df["alpha"] > 0)]
        improve[str(lam)] = bool((sub["G_emp"].values < base[lam]).all())
    summary = {
        "reps": reps, "n_train": n, "n_pop": n_pop, "m_draws": m_draws,
        "max_G_reldev_table": float(tab["G_reldev"].max()),
        "max_G_reldev_lambda_ge_0.1": float(df[df["lambda"] >= 0.1]["G_reldev"].max()),
        "max_xi_absdev_table": float(tab["xi_absdev"].max()),
        "max_chi_absdev_table": float(tab["chi_absdev"].max()),
        "max_abs_G_eq14_minus_direct_test_rep0": float((df["G_test_rep0"] - df["G_eq14_rep0"]).abs().max()),
        "augmentation_improves_over_alpha0_empirical": improve,
        "augmentation_improves_over_alpha0_deterministic": {
            str(lam): bool((df[(df["lambda"] == lam) & (df["alpha"] > 0)]["G_bar"].values
                            < df[(df["lambda"] == lam) & (df["alpha"] == 0)]["G_bar"].values[0]).all())
            for lam in [1e-2, 1e-1, 1.0]
        },
    }
    (RESULTS / "exp1_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def plot(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    labels = [("G", r"$G(\alpha,\lambda)$"), ("xi", r"$\xi_{\alpha,\lambda}$"), ("chi", r"$\chi_{\alpha,\lambda}$")]
    for ax, (k, title) in zip(axes, labels):
        for a, c in zip(config.EXP1_ALPHAS, ["C0", "C1", "C2", "C3"]):
            sub = df[df["alpha"] == a]
            ax.plot(sub["lambda"], sub[f"{k}_emp"], "-", color=c, label=fr"empirical, $\alpha$={a}")
            ax.fill_between(sub["lambda"], sub[f"{k}_emp"] - sub[f"{k}_std"], sub[f"{k}_emp"] + sub[f"{k}_std"],
                            color=c, alpha=0.2)
            ax.plot(sub["lambda"], sub[f"{k}_bar"], "--", color=c, label=fr"deterministic equiv., $\alpha$={a}")
        ax.set_xscale("log")
        ax.set_xlabel(r"ridge parameter $\lambda$")
        ax.set_ylabel(title)
        ax.set_title(title + " (empirical vs deterministic equivalent)")
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(RESULTS / "exp1_figure1.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="use the larger Monte-Carlo configuration")
    run(parser.parse_args().full)
