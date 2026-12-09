import numpy as np
from sklearn.linear_model import Ridge

from src.estimator import SuffStats, fit_augmented_ridge


def _stats(n=60, p=8, q=2, s2=0.3, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, p))
    y = rng.standard_normal((n, q))
    st = SuffStats(p, q)
    st.add(x[:30], x[:30], 30 * s2 * np.eye(p), y[:30])
    st.add(x[30:], x[30:], 30 * s2 * np.eye(p), y[30:])
    return x, y, st.snapshot()


def test_alpha_zero_matches_sklearn_ridge():
    x, y, snap = _stats()
    lam = 0.1
    theta = fit_augmented_ridge(snap, 0.0, lam)
    ref = Ridge(alpha=len(x) * lam, fit_intercept=False).fit(x, y).coef_.T
    np.testing.assert_allclose(theta, ref, atol=1e-8)


def test_noise_injection_is_ridge_with_extra_penalty():
    # mu = x and Lambda = s^2 I make the alpha-mixture a ridge with penalty lam + alpha s^2
    x, y, snap = _stats(s2=0.3)
    theta = fit_augmented_ridge(snap, 0.5, 0.1)
    ref = Ridge(alpha=len(x) * (0.1 + 0.5 * 0.3), fit_intercept=False).fit(x, y).coef_.T
    np.testing.assert_allclose(theta, ref, atol=1e-8)


def test_nested_snapshots_equal_direct_computation():
    x, y, _ = _stats()
    st = SuffStats(8, 2)
    st.add(x[:20], x[:20], np.zeros((8, 8)), y[:20])
    snap = st.snapshot()
    np.testing.assert_allclose(snap["C"], x[:20].T @ x[:20] / 20)
    np.testing.assert_allclose(snap["H"], x[:20].T @ y[:20] / 20)


def test_large_lambda_shrinks_to_zero():
    _, _, snap = _stats()
    assert np.abs(fit_augmented_ridge(snap, 0.3, 1e8)).max() < 1e-6
