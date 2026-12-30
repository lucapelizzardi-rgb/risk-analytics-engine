import numpy as np
import pandas as pd


def validate_weights(weights, tol: float = 1e-6) -> None:
    """Weights must have no NaN and sum to 1."""
    if isinstance(weights, dict):
        weights = pd.Series(weights)

    if not isinstance(weights, pd.Series):
        raise TypeError("weights must be a dict or pandas Series")

    if weights.isnull().any():
        raise ValueError("weights contain NaN values")

    if not np.isclose(weights.sum(), 1.0, atol=tol):
        raise ValueError("weights must sum to 1")


def portfolio_returns(
    asset_returns: pd.DataFrame,
    weights,
) -> pd.Series:
    """Weighted sum of simple asset returns (log returns do not add up across assets)."""
    if not isinstance(asset_returns, pd.DataFrame):
        raise TypeError("asset_returns must be a pandas DataFrame")

    if isinstance(weights, dict):
        weights = pd.Series(weights)

    validate_weights(weights)

    missing_assets = set(weights.index) - set(asset_returns.columns)
    if missing_assets:
        raise ValueError(f"Missing returns for assets: {missing_assets}")

    aligned_returns = asset_returns[weights.index]

    return aligned_returns.dot(weights)
