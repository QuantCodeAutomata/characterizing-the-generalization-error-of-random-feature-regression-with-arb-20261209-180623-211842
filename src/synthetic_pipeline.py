"""Shared Monte-Carlo pipeline of the synthetic experiments (paper Section 4.1): population moments
and streaming training statistics for nested training-set sizes."""

import time
from pathlib import Path

import numpy as np

from data import generate_synthetic as gs
from src import config
from src.augmentation import mc_augmentation_stats
from src.estimator import SuffStats
from src.population import PopulationAccumulator


def _augmented_stats(problem: gs.Problem, x: np.ndarray, m_draws: int, rng: np.random.Generator):
    """Student features, Monte-Carlo mu_x and the batch sum of Lambda for the batch x."""
    feats = gs.student_features(problem, x)
    mu, lam_sum = mc_augmentation_stats(
        lambda a: gs.student_features(problem, a), gs.augment, x, m_draws, rng
    )
    return feats, mu, lam_sum


def estimate_population(
    problem: gs.Problem, n_pop: int, m_draws: int, seed: int = config.SEED_POP, verbose: bool = True
) -> dict[str, np.ndarray]:
    """Population moments of Section 3 from `n_pop` fresh samples with `m_draws` augmentations each.

    Results are cached on disk outside the repository, keyed by the Monte-Carlo configuration.
    """
    cache = Path(config.POP_CACHE_DIR) / (
        f"pop_{n_pop}_{m_draws}_{seed}_{config.SEED_SETUP}_k{config.MASK_KEEP_PROB}_v{config.AUG_NOISE_VAR}_s{config.LABEL_NOISE_VAR}.npz"
    )
    if cache.exists():
        with np.load(cache) as f:
            return {k: f[k] for k in f.files}
    rng = np.random.default_rng(seed)
    acc = PopulationAccumulator(config.P_FEAT, config.P_FEAT)
    start, done = time.time(), 0
    while done < n_pop:
        b = min(config.BATCH_SAMPLES, n_pop - done)
        x = gs.sample_covariates(problem, b, rng)
        feats, mu, lam_sum = _augmented_stats(problem, x, m_draws, rng)
        acc.add(feats, gs.teacher_features(problem, x), mu, lam_sum)
        done += b
        if verbose and (done // b) % 50 == 0:
            print(f"  population {done}/{n_pop} ({time.time() - start:.0f}s)", flush=True)
    pop = acc.finalize(problem["theta_star"], config.LABEL_NOISE_VAR)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **pop)
    return pop


def stream_training_stats(
    problem: gs.Problem, checkpoints: list[int], m_draws: int, seed: int
) -> list[dict[str, np.ndarray]]:
    """One training set of max(checkpoints) samples; returns the statistics of its first n samples
    for every n in `checkpoints` (sorted ascending), see `SuffStats.snapshot`."""
    assert checkpoints == sorted(checkpoints) and checkpoints[0] > 0
    rng = np.random.default_rng(seed)
    stats = SuffStats(config.P_FEAT, 1)
    out: list[dict[str, np.ndarray]] = []
    for target in checkpoints:
        while stats.count < target:
            b = min(config.BATCH_SAMPLES, target - stats.count)
            x = gs.sample_covariates(problem, b, rng)
            feats, mu, lam_sum = _augmented_stats(problem, x, m_draws, rng)
            y = gs.sample_labels(problem, gs.teacher_features(problem, x), rng)
            stats.add(feats, mu, lam_sum, y)
        out.append(stats.snapshot())
    return out
