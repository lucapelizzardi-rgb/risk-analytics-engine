import numpy as np
import pandas as pd
import pytest

from risk_engine.backtesting import christoffersen_test, kupiec_test, rolling_var
from risk_engine.var import historical_var


def test_kupiec_reasonable_model():
    # correct VaR: must not be rejected
    np.random.seed(42)
    returns = np.random.normal(loc=0.0, scale=0.01, size=1000)
    var_95 = np.full_like(returns, 0.0165)

    lr_stat, p_value = kupiec_test(returns, var_95, alpha=0.95)

    assert p_value > 0.001


def test_kupiec_bad_model():
    # VaR too low: must be rejected
    np.random.seed(123)

    returns = np.random.normal(loc=0.0, scale=0.01, size=1000)
    var_95 = np.full_like(returns, 0.005)

    lr_stat, p_value = kupiec_test(returns, var_95, alpha=0.95)

    assert p_value < 0.05


def test_kupiec_invalid_inputs():
    returns = np.array([0.01, -0.02, 0.015])
    var = np.array([0.01, 0.01])  # wrong length

    with pytest.raises(ValueError):
        kupiec_test(returns, var, alpha=0.95)


def test_kupiec_zero_violations():
    lr_stat, p_value = kupiec_test(np.zeros(100), np.full(100, 0.02), alpha=0.99)

    # -2 * 100 * ln(0.99)
    assert lr_stat == pytest.approx(2.0101, abs=1e-4)
    assert p_value == pytest.approx(0.1563, abs=1e-4)


def test_kupiec_all_violations():
    lr_stat, p_value = kupiec_test(np.full(10, -0.05), np.full(10, 0.02), alpha=0.95)

    # -2 * 10 * ln(0.05)
    assert lr_stat == pytest.approx(59.9146, abs=1e-4)
    assert p_value < 1e-10


def test_kupiec_rejects_nan_forecasts():
    with pytest.raises(ValueError, match="NaN"):
        kupiec_test(np.zeros(2), np.array([np.nan, 0.01]))


def test_rolling_var_is_out_of_sample():
    returns = pd.Series(np.random.default_rng(0).normal(0, 0.01, 60))
    forecasts = rolling_var(returns, historical_var, window=50, alpha=0.95)

    assert list(forecasts.index) == list(range(50, 60))
    for t in forecasts.index:
        expected = historical_var(returns.iloc[t - 50 : t], alpha=0.95)
        assert forecasts[t] == pytest.approx(expected)


def test_christoffersen_by_hand():
    # violations 0 0 0 1 1 1: rate 1/3 after a quiet day, 2/2 after a violation, 3/5 overall
    returns = np.array([0, 0, 0, -1, -1, -1])
    lr_stat, _ = christoffersen_test(returns, np.full(6, 0.5))

    split = np.log(1 / 3) + 2 * np.log(2 / 3)
    pooled = 3 * np.log(0.6) + 2 * np.log(0.4)
    assert lr_stat == pytest.approx(2 * (split - pooled))


def test_christoffersen_sees_clusters_kupiec_does_not():
    # 50 violations in 1000 days, all in a row
    returns = np.zeros(1000)
    returns[500:550] = -1
    var = np.full(1000, 0.5)

    assert kupiec_test(returns, var, alpha=0.95)[1] > 0.99
    assert christoffersen_test(returns, var)[1] < 1e-10


def test_christoffersen_without_violations():
    assert christoffersen_test(np.zeros(100), np.full(100, 0.5)) == (0.0, 1.0)
