import numpy as np
import pandas as pd
import pytest

from risk_engine.monte_carlo import monte_carlo_es, monte_carlo_var
from risk_engine.var import parametric_es, parametric_var


def test_monte_carlo_var_positive():
    np.random.seed(0)

    returns = np.random.normal(0, 0.01, size=(1000, 2))
    weights = np.array([0.5, 0.5])

    var_95 = monte_carlo_var(returns, weights, alpha=0.95, n_sims=5000)

    assert var_95 > 0


def test_monte_carlo_invalid_alpha():
    returns = np.random.normal(0, 0.01, size=(100, 2))
    weights = np.array([0.5, 0.5])

    with pytest.raises(ValueError):
        monte_carlo_var(returns, weights, alpha=1.5)


def test_monte_carlo_weights_mismatch():
    returns = np.random.normal(0, 0.01, size=(100, 3))
    weights = np.array([0.5, 0.5])

    with pytest.raises(ValueError):
        monte_carlo_var(returns, weights)


def test_monte_carlo_converges_to_parametric():
    rng = np.random.default_rng(0)
    returns = rng.multivariate_normal([0, 0], [[1e-4, 5e-5], [5e-5, 2e-4]], size=1000)
    weights = np.array([0.6, 0.4])
    portfolio = pd.Series(returns @ weights)

    var = monte_carlo_var(returns, weights, alpha=0.99, n_sims=500_000, seed=1)
    es = monte_carlo_es(returns, weights, alpha=0.99, n_sims=500_000, seed=1)

    assert var == pytest.approx(parametric_var(portfolio, alpha=0.99), rel=0.01)
    assert es == pytest.approx(parametric_es(portfolio, alpha=0.99), rel=0.01)
