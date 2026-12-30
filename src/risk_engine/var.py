import pandas as pd
from scipy.stats import norm


def _validate(returns: pd.Series, alpha: float) -> None:
    if not isinstance(returns, pd.Series):
        raise TypeError("returns must be a pandas Series")
    if returns.empty:
        raise ValueError("returns series is empty")
    if returns.isnull().any():
        raise ValueError("returns contain NaN values")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be between 0 and 1")


def historical_var(returns: pd.Series, alpha: float = 0.99) -> float:
    """Historical VaR: empirical quantile of the returns."""
    _validate(returns, alpha)
    return -float(returns.quantile(1 - alpha))


def historical_es(returns: pd.Series, alpha: float = 0.99) -> float:
    """Historical ES: average loss beyond the VaR."""
    _validate(returns, alpha)
    return -float(returns[returns <= returns.quantile(1 - alpha)].mean())


def parametric_var(returns: pd.Series, alpha: float = 0.99) -> float:
    """Gaussian VaR."""
    _validate(returns, alpha)
    return -float(returns.mean() + returns.std() * norm.ppf(1 - alpha))


def parametric_es(returns: pd.Series, alpha: float = 0.99) -> float:
    """Gaussian ES."""
    _validate(returns, alpha)
    z = norm.ppf(1 - alpha)
    return -float(returns.mean() - returns.std() * norm.pdf(z) / (1 - alpha))


def cornish_fisher_var(returns: pd.Series, alpha: float = 0.99) -> float:
    """Gaussian VaR corrected for skewness and kurtosis."""
    _validate(returns, alpha)

    # sample skewness and excess kurtosis
    x = returns.to_numpy()
    x = (x - x.mean()) / x.std()
    s, k = (x**3).mean(), (x**4).mean() - 3

    z = norm.ppf(1 - alpha)
    z_cf = (
        z
        + (z**2 - 1) * s / 6
        + (z**3 - 3 * z) * k / 24
        - (2 * z**3 - 5 * z) * s**2 / 36
    )
    return -float(returns.mean() + returns.std() * z_cf)


def ewma_var(returns: pd.Series, alpha: float = 0.99, decay: float = 0.94) -> float:
    """Gaussian VaR with EWMA volatility (RiskMetrics, zero mean)."""
    _validate(returns, alpha)
    if not (0.0 < decay < 1.0):
        raise ValueError("decay must be between 0 and 1")

    # recent days weigh more: weight decay**i for i days ago
    variance = (returns**2).ewm(alpha=1 - decay).mean().iloc[-1]
    return -float(variance**0.5 * norm.ppf(1 - alpha))
