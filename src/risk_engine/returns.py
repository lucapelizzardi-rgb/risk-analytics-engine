import numpy as np
import pandas as pd


def compute_returns(
    prices: pd.DataFrame,
    method: str = "simple",
    dropna: bool = True,
) -> pd.DataFrame:
    """Simple or log returns from prices."""
    if not isinstance(prices, pd.DataFrame):
        raise TypeError("prices must be a pandas DataFrame")

    if (prices <= 0).any().any():
        raise ValueError("prices must be strictly positive")

    if method not in {"log", "simple"}:
        raise ValueError("method must be 'log' or 'simple'")

    if method == "log":
        returns = np.log(prices / prices.shift(1))
    else:
        returns = prices.pct_change()

    if dropna:
        returns = returns.dropna()

    return returns


def aggregate_returns(
    returns: pd.DataFrame,
    horizon_days: int,
    method: str = "simple",
) -> pd.DataFrame:
    """Returns over a rolling horizon: simple returns compound, log returns add up."""
    if horizon_days < 1:
        raise ValueError("horizon_days must be >= 1")

    if method not in {"log", "simple"}:
        raise ValueError("method must be 'log' or 'simple'")

    if method == "log":
        return returns.rolling(horizon_days).sum().dropna()

    # (1 + r1)(1 + r2)... - 1, computed through logs
    return np.expm1(np.log1p(returns).rolling(horizon_days).sum()).dropna()
