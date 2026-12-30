import numpy as np
import pandas as pd
import pytest

from risk_engine.returns import compute_returns, aggregate_returns


def test_log_returns_simple_case():
    prices = pd.DataFrame(
        {
            "A": [100.0, 200.0],
        }
    )
    returns = compute_returns(prices, method="log")
    expected = np.log(2.0)

    assert np.isclose(returns.iloc[0, 0], expected)


def test_prices_must_be_positive():
    prices = pd.DataFrame(
        {
            "A": [100.0, 0.0],
        }
    )
    with pytest.raises(ValueError):
        compute_returns(prices)


def test_aggregate_returns():
    returns = pd.DataFrame(
        {
            "A": [0.01, 0.02, -0.01],
        }
    )
    agg = aggregate_returns(returns, horizon_days=2, method="log")

    expected = 0.01 + 0.02
    assert np.isclose(agg.iloc[0, 0], expected)


def test_default_simple_returns_compound_over_time():
    returns = compute_returns(pd.DataFrame({"A": [100.0, 110.0, 121.0]}))
    agg = aggregate_returns(returns, horizon_days=2)

    assert np.isclose(agg.iloc[0, 0], 0.21)


def test_log_and_simple_aggregation_agree():
    prices = pd.DataFrame({"A": [100.0, 90.0, 120.0, 60.0]})
    log = aggregate_returns(compute_returns(prices, method="log"), 3, method="log")
    simple = aggregate_returns(compute_returns(prices, method="simple"), 3, method="simple")

    assert np.isclose(np.expm1(log.iloc[0, 0]), -0.40)
    assert np.isclose(simple.iloc[0, 0], -0.40)
