import numpy as np
import pandas as pd
import pytest

from risk_engine.var import historical_var, historical_es


def test_historical_var_simple():
    returns = pd.Series([-0.02, -0.01, 0.0, 0.01, 0.02])
    var_95 = historical_var(returns, alpha=0.95)

    assert var_95 >= 0
    assert var_95 >= 0.01
    assert var_95 <= 0.02


def test_historical_es_simple():
    returns = pd.Series([-0.02, -0.01, 0.0, 0.01, 0.02])
    es_95 = historical_es(returns, alpha=0.95)

    assert es_95 >= 0
    assert es_95 >= historical_var(returns, alpha=0.95)


def test_invalid_alpha():
    returns = pd.Series([0.01, -0.01])

    with pytest.raises(ValueError):
        historical_var(returns, alpha=1.5)

from risk_engine.var import cornish_fisher_var, ewma_var, parametric_es, parametric_var


def test_parametric_var_positive():
    returns = pd.Series(np.random.normal(0, 0.01, size=10_000))
    var_99 = parametric_var(returns, alpha=0.99)

    assert var_99 > 0


def test_cornish_fisher_differs_from_gaussian():
    returns = pd.Series(np.random.normal(0, 0.01, size=10_000) ** 3)

    var_gauss = parametric_var(returns, alpha=0.99)
    var_cf = cornish_fisher_var(returns, alpha=0.99)

    assert not np.isclose(var_gauss, var_cf)


def test_parametric_es_standard_normal():
    # ES 97.5% of N(0,1) is 2.3378
    x = pd.Series(np.random.default_rng(0).normal(size=100))
    x = (x - x.mean()) / x.std(ddof=1)

    assert parametric_es(x, alpha=0.975) == pytest.approx(2.3378, abs=1e-4)


def test_ewma_by_hand():
    # weights 0.5 and 1, normalised
    variance = (0.5 * 0.01**2 + 0.03**2) / 1.5
    var = ewma_var(pd.Series([0.01, -0.03]), alpha=0.99, decay=0.5)

    assert var == pytest.approx(2.32635 * variance**0.5, rel=1e-5)
