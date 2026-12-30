import numpy as np
import pandas as pd
import pytest

from risk_engine.portfolio import portfolio_returns, validate_weights
from risk_engine.returns import compute_returns


def test_portfolio_returns_simple_case():
    returns = pd.DataFrame(
        {
            "A": [0.01, 0.02],
            "B": [0.00, -0.01],
        }
    )
    weights = {"A": 0.6, "B": 0.4}

    port_ret = portfolio_returns(returns, weights)

    expected = 0.6 * returns["A"] + 0.4 * returns["B"]
    assert np.allclose(port_ret.values, expected.values)


def test_weights_must_sum_to_one():
    returns = pd.DataFrame({"A": [0.01], "B": [0.02]})
    weights = {"A": 0.7, "B": 0.4}

    with pytest.raises(ValueError):
        portfolio_returns(returns, weights)


def test_portfolio_return_from_prices_matches_wealth():
    # half at +50%, half at -40%: 100 becomes 105
    prices = pd.DataFrame({"A": [100.0, 150.0], "B": [100.0, 60.0]})
    port_ret = portfolio_returns(compute_returns(prices), {"A": 0.5, "B": 0.5})

    assert np.isclose(port_ret.iloc[0], 0.05)


def test_nan_weight_is_reported_as_nan():
    with pytest.raises(ValueError, match="NaN"):
        validate_weights({"A": 0.5, "B": np.nan})
