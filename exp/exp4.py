"""Experiment 4 (paper Figure 5): MNIST inpainting with a frozen random nonlinear feature map;
deterministic equivalents and bias-variance decomposition for three augmentation schemes.

Run: python -m exp.exp4 [--full]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data.data_loader import load_mnist_inpainting
from src import config
from src import inpainting as ip
from src.mlp import init_mlp, mlp_forward

RESULTS = Path(__file__).resolve().parents[1] / "results"


def run(full: bool) -> pd.DataFrame:
    reps = config.EXP4_REPS_FULL if full else config.EXP4_REPS_RUN
    m_draws = config.EXP4_M_FULL if full else config.EXP4_M_RUN
    data = load_mnist_inpainting()
    x, y, xt, yt = data["X_train"], data["Y_train"], data["X_test"], data["Y_test"]
    p = config.EXP4_P
    layers = init_mlp([x.shape[1], *config.EXP4_HIDDEN, p], np.random.default_rng(config.EXP4_SEED_MLP))

    def feature_fn(z: np.ndarray) -> np.ndarray:
        return mlp_forward(layers, z, config.EXP4_ACTIVATION)

    ratios = config.EXP4_ASPECT_RATIOS
    sizes = [min(config.EXP3_N_MAX, int(round(p / r))) for r in ratios]
    order = np.argsort(sizes)
    ratios_s, sizes_s = [ratios[i] for i in order], [sizes[i] for i in order]
    print(f"exp4: p={p} n={sizes_s} reps={reps} M={m_draws}", flush=True)
    f_test = np.concatenate([feature_fn(xt[i : i + 2000]) for i in range(0, xt.shape[0], 2000)])
    frames, t0 = [], time.time()
    for scheme in config.SCHEMES:
        stats_fn = ip.monte_carlo_scheme_stats(scheme, feature_fn, m_draws)
        pop = ip.estimate_inpainting_population(
            x, y, stats_fn, np.random.default_rng(config.SEED_MNIST), batch=250
        )
        print(f"  {scheme}: population done ({time.time() - t0:.0f}s)", flush=True)
        emp = ip.empirical_sweep(
            pop, x, y, f_test, yt, stats_fn, sizes_s, config.MNIST_ALPHAS, config.MNIST_LAMBDA, reps,
            config.SEED_MNIST + 1,
        )
        frames.append(ip.sweep_table(pop, emp, ratios_s, sizes_s, config.MNIST_ALPHAS, config.MNIST_LAMBDA, scheme))
        print(f"  {scheme} done ({time.time() - t0:.0f}s)", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(RESULTS / "exp4_metrics.csv", index=False)
    ip.plot_sweep(df, "MNIST inpainting, random feature map (Figure 5)", RESULTS / "exp4_figure5.png")
    print(df[df["ratio"] == 1.0].round(4).to_string())
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="use the larger Monte-Carlo configuration")
    run(parser.parse_args().full)
