import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2


def rolling_var(returns: pd.Series, var_func, window: int, alpha: float = 0.99) -> pd.Series:
    """One-day-ahead VaR: the value at t uses only the `window` returns up to t-1."""
    if not 1 <= window < len(returns):
        raise ValueError("window must be between 1 and len(returns) - 1")

    estimates = returns.rolling(window).apply(lambda sample: var_func(sample, alpha=alpha))
    return estimates.shift(1).iloc[window:]


def _violations(returns, var_series):
    """True on the days when the loss exceeds the VaR."""
    returns, var_series = np.asarray(returns), np.asarray(var_series)

    if len(returns) != len(var_series):
        raise ValueError("Returns and VaR series must have same length")
    if len(returns) == 0 or np.isnan(returns).any() or np.isnan(var_series).any():
        raise ValueError("returns and VaR series must be non-empty and without NaN")

    return -returns > var_series


def _log_lik(hits, p=None):
    """Bernoulli log-likelihood, at the observed rate if p is not given."""
    x, n = hits.sum(), len(hits)
    if p is None:
        p = x / max(n, 1)
    return xlogy(x, p) + xlogy(n - x, 1 - p)  # xlogy(0, 0) = 0


def _lr_test(log_lik_null, log_lik_alt):
    lr = max(0.0, float(2 * (log_lik_alt - log_lik_null)))
    return lr, float(chi2.sf(lr, df=1))


def kupiec_test(returns, var_series, alpha=0.95):
    """Kupiec test: is the violation rate 1 - alpha? Returns LR and p-value."""
    if not (0 < alpha < 1):
        raise ValueError("alpha must be in (0,1)")

    hits = _violations(returns, var_series)
    return _lr_test(_log_lik(hits, 1 - alpha), _log_lik(hits))


def christoffersen_test(returns, var_series):
    """Christoffersen test: are violations independent from day to day? Returns LR and p-value."""
    hits = _violations(returns, var_series)
    yesterday, today = hits[:-1], hits[1:]

    # one violation rate for all days vs one rate per state of the day before
    split = _log_lik(today[yesterday]) + _log_lik(today[~yesterday])
    return _lr_test(_log_lik(today), split)
