import numpy as np


def _simulate_portfolio(returns, weights, alpha, n_sims, seed):
    returns = np.asarray(returns)
    weights = np.asarray(weights)

    if returns.ndim != 2:
        raise ValueError("returns must be a 2D array (T x N)")
    if weights.ndim != 1 or weights.shape[0] != returns.shape[1]:
        raise ValueError("weights dimension mismatch")
    if not (0 < alpha < 1):
        raise ValueError("alpha must be in (0,1)")

    # correlated normal scenarios via Cholesky
    mu = returns.mean(axis=0)
    chol = np.linalg.cholesky(np.cov(returns, rowvar=False))
    z = np.random.default_rng(seed).standard_normal((n_sims, returns.shape[1]))

    return (z @ chol.T + mu) @ weights


def monte_carlo_var(returns, weights, alpha=0.95, n_sims=10000, seed=None):
    """Multivariate Gaussian Monte Carlo VaR."""
    simulated = _simulate_portfolio(returns, weights, alpha, n_sims, seed)
    return -float(np.quantile(simulated, 1 - alpha))


def monte_carlo_es(returns, weights, alpha=0.95, n_sims=10000, seed=None):
    """Multivariate Gaussian Monte Carlo ES."""
    simulated = _simulate_portfolio(returns, weights, alpha, n_sims, seed)
    return -float(simulated[simulated <= np.quantile(simulated, 1 - alpha)].mean())
