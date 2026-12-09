"""Integration tests of the experiment workflow (empirical sweep vs deterministic equivalent) on small inputs."""

import numpy as np

from src import inpainting as ip

P, Q_OUT, N_TRAIN = 15, 3, 6000


def _toy_inpainting_data(seed: int = 0):
    rng = np.random.default_rng(seed)
    x = np.abs(rng.standard_normal((N_TRAIN + 2000, P))) * np.sqrt(1.0 / np.arange(1, P + 1))
    beta = rng.standard_normal((P, Q_OUT))
    y = x @ beta + 0.3 * rng.standard_normal((x.shape[0], Q_OUT))
    return x[:N_TRAIN], y[:N_TRAIN], x[N_TRAIN:], y[N_TRAIN:]


def test_sweep_matches_deterministic_equivalent_and_augmentation_cuts_variance():
    x, y, xt, yt = _toy_inpainting_data()
    stats_fn = ip.identity_scheme_stats("saltpepper")
    pop = ip.estimate_inpainting_population(x, y, stats_fn, np.random.default_rng(1))
    sizes, alphas = [15, 300], [0.0, 0.5]
    emp = ip.empirical_sweep(pop, x, y, xt, yt, stats_fn, sizes, alphas, 1e-3, 30, 2)
    df = ip.sweep_table(pop, emp, [P / n for n in sizes], sizes, alphas, 1e-3, "saltpepper")
    assert len(df) == 4 and np.isfinite(df[["G_emp", "G_bar", "bias2_emp", "V_emp"]].values).all()
    assert (df["V_bar"] >= 0).all()
    large = df[df["n"] == 300]
    assert ((large["G_pop_emp"] - large["G_bar"]).abs() / large["G_bar"]).max() < 0.05
    small = df[df["n"] == 15].set_index("alpha")
    assert small.loc[0.5, "V_emp"] < small.loc[0.0, "V_emp"]
