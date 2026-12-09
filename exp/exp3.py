"""Experiment 3 (paper Figure 4): MNIST inpainting with the identity feature map; deterministic
equivalents and bias-variance decomposition across aspect ratios for three augmentation schemes.

Run: python -m exp.exp3 [--full]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data.data_loader import load_mnist_inpainting
from src import config
from src import inpainting as ip

RESULTS = Path(__file__).resolve().parents[1] / "results"


def run(full: bool) -> pd.DataFrame:
    reps = config.EXP3_REPS_FULL if full else config.EXP3_REPS_RUN
    data = load_mnist_inpainting()
    x, y, xt, yt = data["X_train"], data["Y_train"], data["X_test"], data["Y_test"]
    d = x.shape[1]
    ratios = config.EXP3_ASPECT_RATIOS
    sizes = [min(config.EXP3_N_MAX, int(round(d / r))) for r in ratios]
    order = np.argsort(sizes)  # ascending n (descending ratio) for the nested subsamples
    ratios_s, sizes_s = [ratios[i] for i in order], [sizes[i] for i in order]
    print(f"exp3: d={d} n={sizes_s} reps={reps}", flush=True)
    frames, t0 = [], time.time()
    for scheme in config.SCHEMES:
        stats_fn = ip.identity_scheme_stats(scheme)
        pop = ip.estimate_inpainting_population(x, y, stats_fn, np.random.default_rng(config.SEED_MNIST))
        emp = ip.empirical_sweep(
            pop, x, y, xt, yt, stats_fn, sizes_s, config.MNIST_ALPHAS, config.MNIST_LAMBDA, reps,
            config.SEED_MNIST + 1,
        )
        frames.append(ip.sweep_table(pop, emp, ratios_s, sizes_s, config.MNIST_ALPHAS, config.MNIST_LAMBDA, scheme))
        print(f"  {scheme} done ({time.time() - t0:.0f}s)", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(RESULTS / "exp3_metrics.csv", index=False)
    ip.plot_sweep(df, "MNIST inpainting, identity feature map (Figure 4)", RESULTS / "exp3_figure4.png")
    print(df[df["ratio"] == 1.0].round(4).to_string())
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="use the larger repetition count")
    run(parser.parse_args().full)
