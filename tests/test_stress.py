import numpy as np
import pandas as pd
import pytest

from risk_engine.stress import apply_stress, historical_scenario


def test_stress_increases_volatility():
    np.random.seed(0)

    returns = np.random.normal(0, 0.01, size=(1000, 2))
    stressed = apply_stress(returns, shock_vol=2.0)

    assert stressed.std() > returns.std()


def test_stress_negative_vol_error():
    returns = np.random.normal(0, 0.01, size=(100, 2))

    with pytest.raises(ValueError):
        apply_stress(returns, shock_vol=-1)


def test_historical_scenario_compounds_inside_window():
    returns = pd.Series([0.5, -0.1, -0.2, 0.5], index=pd.date_range("2020-01-01", periods=4))

    # 0.9 * 0.8 - 1
    assert historical_scenario(returns, "2020-01-02", "2020-01-03") == pytest.approx(-0.28)

    with pytest.raises(ValueError):
        historical_scenario(returns, "2021-01-01", "2021-02-01")
