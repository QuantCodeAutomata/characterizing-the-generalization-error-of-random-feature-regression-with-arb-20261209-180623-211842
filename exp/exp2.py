"""Experiment 2 (paper Figure 2): bias-variance decomposition of the augmented ridge estimator over
the aspect ratio n/p at fixed lambda.

Run: python -m exp.exp2 [--full]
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
from src.bias_variance import empirical_bias_variance
from src.deterministic_equivalent import deterministic_equivalent
from src.estimator import fit_augmented_ridge, quadratic_error_terms

RESULTS = Path(__file__).resolve().parents[1] / "results"


def run(full: bool) -> pd.DataFrame:
    reps = config.EXP2_REPS_FULL if full else config.EXP2_REPS_RUN
    n_pop = config.N_POP_FULL if full else config.N_POP_RUN
    m_draws = config.M_AUG_FULL if full else config.M_AUG_RUN
    ratios, alphas, lam = config.EXP2_ASPECT_RATIOS, config.EXP2_ALPHAS, config.EXP2_LAMBDA
    sizes = [int(round(r * config.P_FEAT)) for r in ratios]
    print(f"exp2: n={sizes} R={reps} N_pop={n_pop} M={m_draws} lambda={lam}", flush=True)
    problem = gs.build_problem()
    t0 = time.time()
    pop = sp.estimate_population(problem, n_pop, m_draws)

    thetas = np.zeros((reps, len(sizes), len(alphas), config.P_FEAT, 1))
    g = np.zeros((reps, len(sizes), len(alphas), 1))
    for r in range(reps):
        snaps = sp.stream_training_stats(problem, sizes, m_draws, config.SEED_TRAIN + 500 + r)
        for i, stats in enumerate(snaps):
            for j, a in enumerate(alphas):
                theta = fit_augmented_ridge(stats, a, lam)
                thetas[r, i, j] = theta
                g[r, i, j] = quadratic_error_terms(pop, theta)["G"]
        print(f"  repetition {r + 1}/{reps} done ({time.time() - t0:.0f}s)", flush=True)

    sigma2 = float(pop["sigma2"][0])
    rows = []
    for i, (ratio, n) in enumerate(zip(ratios, sizes)):
        for j, a in enumerate(alphas):
            emp = empirical_bias_variance(pop, thetas[:, i, j], g[:, i, j])
            de = deterministic_equivalent(pop, n, a, lam)
            rows.append({
                "n_over_p": ratio, "n": n, "alpha": a,
                "G_emp": emp["G"][0], "G_std": emp["G_std"][0], "G_bar": de["G_bar"][0],
                "bias2_emp": emp["bias2"][0], "bias2_bar": de["bias2_bar"][0],
                "V_emp": emp["V"][0], "V_bar": de["V_bar"][0],
                "V_minus_sigma2_emp": emp["V"][0] - sigma2, "V_minus_sigma2_bar": de["V_bar"][0] - sigma2,
            })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "exp2_metrics.csv", index=False)
    summarize(df, reps, n_pop, m_draws, sigma2)
    plot(df)
    return df


def _monotone_decreasing(values: np.ndarray, tol: float) -> bool:
    return bool(np.all(np.diff(values) <= tol))


def summarize(df: pd.DataFrame, reps: int, n_pop: int, m_draws: int, sigma2: float) -> None:
    """Aggregate checks of the paper's claims, saved as JSON."""
    v_dec_alpha, v_dec_n, bias_change = {}, {}, {}
    for key in ("emp", "bar"):
        v_dec_alpha[key] = {
            str(r): _monotone_decreasing(sub.sort_values("alpha")[f"V_{key}"].values, 1e-6)
            for r, sub in df.groupby("n_over_p")
        }
        v_dec_n[key] = {
            str(a): _monotone_decreasing(sub.sort_values("n")[f"V_{key}"].values, 1e-6)
            for a, sub in df.groupby("alpha")
        }
    for r, sub in df.groupby("n_over_p"):
        base = sub[sub["alpha"] == 0.0]["bias2_emp"].iloc[0]
        bias_change[str(r)] = float(sub["bias2_emp"].max() - base)
    summary = {
        "reps": reps, "n_pop": n_pop, "m_draws": m_draws, "sigma2": sigma2,
        "V_decreasing_in_alpha": v_dec_alpha, "V_decreasing_in_n": v_dec_n,
        "max_bias2_increase_vs_alpha0_per_ratio_emp": bias_change,
        "max_G_absdev": float((df["G_emp"] - df["G_bar"]).abs().max()),
        "max_bias2_absdev": float((df["bias2_emp"] - df["bias2_bar"]).abs().max()),
        "max_V_absdev": float((df["V_emp"] - df["V_bar"]).abs().max()),
    }
    (RESULTS / "exp2_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def plot(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    labels = [("G", r"$\mathbb{E}[G]$"), ("bias2", r"bias$^2$"), ("V", "variance $V$")]
    for ax, (k, title) in zip(axes, labels):
        for a, c in zip(config.EXP2_ALPHAS, ["C0", "C1", "C2", "C3"]):
            sub = df[df["alpha"] == a]
            ax.plot(sub["n_over_p"], sub[f"{k}_emp"], "-o", ms=3, color=c, label=fr"empirical, $\alpha$={a}")
            if k == "G":
                ax.fill_between(sub["n_over_p"], sub["G_emp"] - sub["G_std"], sub["G_emp"] + sub["G_std"],
                                color=c, alpha=0.2)
            ax.plot(sub["n_over_p"], sub[f"{k}_bar"], "--", color=c, label=fr"deterministic equiv., $\alpha$={a}")
        ax.set_xscale("log")
        ax.set_xlabel("aspect ratio n/p")
        ax.set_ylabel(title)
        ax.set_title(title + r" at $\lambda$=" + str(config.EXP2_LAMBDA))
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(RESULTS / "exp2_figure2.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="use the larger Monte-Carlo configuration")
    run(parser.parse_args().full)
