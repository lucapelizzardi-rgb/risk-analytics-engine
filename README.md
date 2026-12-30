# risk-analytics-engine

A small Python library for portfolio market risk: Value at Risk (historical, parametric, Cornish-Fisher, EWMA, Monte Carlo), Expected Shortfall, stress tests and out-of-sample backtesting.

## Main result

Four VaR models are tested on five US industry portfolios over 6,039 days, from 2002 to 2025. None passes both the Kupiec and the Christoffersen test. Models that weight the window equally react late, so their violations cluster in crises. EWMA volatility removes the clustering at 95%, but at 99% it still has twice the expected violations, because returns have fatter tails than a normal distribution.

## Installation

Python 3.10 or later.

```
git clone https://github.com/lucapelizzardi-rgb/risk-analytics-engine.git
cd risk-analytics-engine
pip install ".[report,dev]"
```

`python scripts/run_report.py` downloads the data and reproduces the results. `pytest` runs the tests, including the example below.

## Example

```python
>>> import pandas as pd
>>> from risk_engine.returns import compute_returns
>>> from risk_engine.portfolio import portfolio_returns
>>> from risk_engine.var import historical_var, historical_es, parametric_var, parametric_es
>>> from risk_engine.backtesting import kupiec_test

>>> prices = pd.DataFrame({
...     "A": [100, 102, 99, 101, 98, 103, 104],
...     "B": [50, 50.5, 50, 49, 49.5, 50, 51],
... })
>>> returns = portfolio_returns(compute_returns(prices), {"A": 0.6, "B": 0.4})

>>> print(f"historical  VaR {historical_var(returns, alpha=0.95):.4f}  ES {historical_es(returns, alpha=0.95):.4f}")
historical  VaR 0.0196  ES 0.0216
>>> print(f"parametric  VaR {parametric_var(returns, alpha=0.95):.4f}  ES {parametric_es(returns, alpha=0.95):.4f}")
parametric  VaR 0.0285  ES 0.0371

>>> # 100 days without a violation do not reject a 99% VaR
>>> lr, p_value = kupiec_test([0.0] * 100, [0.02] * 100, alpha=0.99)
>>> print(f"LR {lr:.2f}  p-value {p_value:.2f}")
LR 2.01  p-value 0.16

```

VaR and ES are positive losses, in the same unit as the returns.

## Data

[Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), 5 Industry Portfolios, daily.
