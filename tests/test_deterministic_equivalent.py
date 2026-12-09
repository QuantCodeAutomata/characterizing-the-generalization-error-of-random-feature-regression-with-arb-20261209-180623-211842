import numpy as np

from src.deterministic_equivalent import deterministic_equivalent
from src.estimator import SuffStats, fit_augmented_ridge, quadratic_error_terms
from tests.conftest import make_linear_problem


def test_alpha_zero_fixed_point_is_standard_ridge_equivalent(linear_problem):
    pop, *_ = linear_problem
    n, lam = 100, 0.05
    de = deterministic_equivalent(pop, n, 0.0, lam)
    assert de["B"][1, 1] == 0 and de["B"][0, 1] == 0 and 0 < de["B"][0, 0] <= 1.0


def test_large_lambda_limit_gives_null_predictor_error(linear_problem):
    pop, *_ = linear_problem
    de = deterministic_equivalent(pop, 100, 0.5, 1e9)
    ts = pop["theta_star"]
    null = np.einsum("pq,pq->q", ts, pop["Sigma_starstar"] @ ts) + pop["sigma2"]
    np.testing.assert_allclose(de["G_bar"], null, rtol=1e-4)


def test_variance_nonnegative_and_decreasing_in_n(linear_problem):
    pop, *_ = linear_problem
    v = [deterministic_equivalent(pop, n, 0.0, 0.05)["V_bar"].mean() for n in (50, 200, 800)]
    assert all(x > 0 for x in v) and v[0] > v[1] > v[2]


def test_augmentation_reduces_variance_when_n_small(linear_problem):
    pop, *_ = linear_problem
    v0 = deterministic_equivalent(pop, 30, 0.0, 0.01)["V_bar"].mean()
    v8 = deterministic_equivalent(pop, 30, 0.8, 0.01)["V_bar"].mean()
    assert v8 < v0


def test_equivalent_matches_monte_carlo_error():
    pop, spec, beta, s = make_linear_problem(p=20, n_pop=300000, seed=3)
    n, reps, lam = 40, 300, 0.05
    rng = np.random.default_rng(5)
    for alpha in (0.0, 0.6):
        g = []
        for _ in range(reps):
            x = rng.standard_normal((n, 20)) * np.sqrt(spec)
            y = x @ beta + 0.5 * rng.standard_normal((n, 2))
            st = SuffStats(20, 2)
            st.add(x, x, n * s**2 * np.eye(20), y)
            theta = fit_augmented_ridge(st.snapshot(), alpha, lam)
            g.append(quadratic_error_terms(pop, theta)["G"])
        emp = np.mean(g, axis=0)
        de = deterministic_equivalent(pop, n, alpha, lam)["G_bar"]
        np.testing.assert_allclose(emp, de, rtol=0.15)
