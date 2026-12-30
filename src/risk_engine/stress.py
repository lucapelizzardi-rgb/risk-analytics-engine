import numpy as np
import pandas as pd


def apply_stress(returns, shock_mean=0.0, shock_vol=1.0):
    """Shift the mean by shock_mean and multiply the volatility by shock_vol."""
    returns = np.asarray(returns)

    if shock_vol <= 0:
        raise ValueError("shock_vol must be positive")

    mean = returns.mean(axis=0)
    return (returns - mean) * shock_vol + mean + shock_mean


def historical_scenario(returns: pd.Series, start, end) -> float:
    """Compounded return of a past period, both dates included."""
    window = returns.loc[start:end]
    if window.empty:
        raise ValueError("no returns between start and end")

    return float((1 + window).prod() - 1)
