# risk-analytics-engine

[![tests](https://github.com/lucapelizzardi-rgb/risk-analytics-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/lucapelizzardi-rgb/risk-analytics-engine/actions/workflows/tests.yml)

A small Python library for portfolio market risk: Value at Risk (historical, parametric, Cornish-Fisher, EWMA, Monte Carlo), Expected Shortfall, stress testing, and out-of-sample backtesting with the Kupiec and Christoffersen tests.

> **[IT]** Libreria Python per il rischio di mercato di un portafoglio: VaR (storico, parametrico, Cornish-Fisher, EWMA, Monte Carlo), Expected Shortfall, stress test e verifica fuori campione con i test di Kupiec e Christoffersen.

## Result: does the VaR hold up out of sample?

Equal-weighted portfolio of five US industry portfolios, rebalanced daily. Every day from 2002 to 2025 the VaR is estimated on the previous 500 trading days and compared with the next day's return: 6,039 forecasts.

![Daily returns with the historical and EWMA 99% VaR, 2002-2025](docs/var_backtest.png)

| Model | Level | Expected violations | Observed | Kupiec p | Christoffersen p |
|---|---|---|---|---|---|
| Historical | 95% | 302.0 | 316 | 0.41 | 4.9e-08 |
| Parametric | 95% | 302.0 | 329 | 0.12 | 6.5e-09 |
| Cornish-Fisher | 95% | 302.0 | 335 | 0.055 | 2.1e-08 |
| EWMA | 95% | 302.0 | 344 | 0.015 | 0.43 |
| Historical | 99% | 60.4 | 100 | 2.9e-06 | 5.3e-06 |
| Parametric | 99% | 60.4 | 145 | 1.8e-20 | 8.2e-09 |
| Cornish-Fisher | 99% | 60.4 | 75 | 0.069 | 0.0025 |
| EWMA | 99% | 60.4 | 125 | 2.8e-13 | 0.0054 |

Kupiec tests the number of violations, Christoffersen their independence from one day to the next. At the 5% significance level no model passes both tests, at either level:

- With equal weights on the window, violations cluster: 34 of the 100 violations of the historical 99% VaR fall in 2008 and 2020.
- EWMA reacts faster. At 95% its violations are no longer clustered, but there are too many of them.
- At 99% the two Gaussian models, parametric and EWMA, have more than twice the expected violations: daily returns have fatter tails than a normal distribution.
- Cornish-Fisher has the best count at 99%, but it is unstable. On the last 500 days it gives 5.34% against 2.38% for the historical VaR, because the sample excess kurtosis is 16.8.

With the same weights, the portfolio returns -38.62% from 15 September to 20 November 2008 and -34.06% from 20 February to 23 March 2020.

### Data

[Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), 5 Industry Portfolios, daily value-weighted returns, 3 January 2000 to 31 December 2025, from the October 2026 CRSP file. Later downloads may differ slightly, since the library revises its history.

| Portfolio | Industries |
|---|---|
| Cnsmr | Consumer goods, wholesale, retail, some services |
| Manuf | Manufacturing, energy, utilities |
| HiTec | Business equipment, telephone and television |
| Hlth | Healthcare, medical equipment, drugs |
| Other | Finance, construction, transport, mines, hotels, entertainment and the rest |

## Installation

Python 3.10 or later.

```
git clone https://github.com/lucapelizzardi-rgb/risk-analytics-engine.git
cd risk-analytics-engine
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS and Linux, then:

```
pip install ".[report,dev]"
```

Reproduce the table and the chart above (the first run downloads a 0.5 MB file into `data/`):

```
python scripts/run_report.py
```

Run the tests, which also execute the example below:

```
pytest
```

## Usage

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

VaR and ES are returned as positive losses, in the same unit as the returns.

## Method

Let $r_t$ be the simple portfolio return, $\alpha$ the confidence level, $\mu$ and $\sigma$ the sample mean and standard deviation, $z = \Phi^{-1}(1-\alpha)$.

| Quantity | Formula | Function |
|---|---|---|
| Portfolio return | $r_t = \sum_i w_i r_{i,t}$, with simple returns | `portfolio_returns` |
| Historical VaR | $-q_{1-\alpha}(r)$, the empirical quantile | `historical_var` |
| Historical ES | $-\mathrm{mean}(r_t : r_t \le q_{1-\alpha})$ | `historical_es` |
| Parametric VaR | $-(\mu + \sigma z)$ | `parametric_var` |
| Parametric ES | $-\mu + \sigma \varphi(z)/(1-\alpha)$ | `parametric_es` |
| Cornish-Fisher VaR | $-(\mu + \sigma z_{CF})$ | `cornish_fisher_var` |
| EWMA VaR | $-\sigma_t z$, with $\sigma_t^2 = 0.94\,\sigma_{t-1}^2 + 0.06\,r_{t-1}^2$ | `ewma_var` |
| Monte Carlo VaR, ES | Quantile and tail mean of $w^\top(\mu + L\varepsilon)$, with $LL^\top = \Sigma$ and $\varepsilon \sim N(0, I)$ | `monte_carlo_var`, `monte_carlo_es` |

The Cornish-Fisher quantile corrects $z$ for skewness $S$ and excess kurtosis $K$:

$$z_{CF} = z + \frac{(z^2-1)S}{6} + \frac{(z^3-3z)K}{24} - \frac{(2z^3-5z)S^2}{36}$$

The Kupiec test compares the violation rate $\hat p = x/T$ with $p = 1-\alpha$. If the VaR is correct and violations are independent, the statistic is asymptotically $\chi^2_1$:

$$LR = -2 \ln \frac{(1-p)^{T-x} p^x}{(1-\hat p)^{T-x} \hat p^x}$$

The Christoffersen test compares one violation rate $\pi$ for all days with two rates, $\pi_0$ after a quiet day and $\pi_1$ after a violation. With $n_{ij}$ the number of days in state $j$ after a day in state $i$, the statistic is also asymptotically $\chi^2_1$:

$$LR = -2 \ln \frac{(1-\pi)^{n_{00}+n_{10}} \pi^{n_{01}+n_{11}}}{(1-\pi_0)^{n_{00}} \pi_0^{n_{01}} (1-\pi_1)^{n_{10}} \pi_1^{n_{11}}}$$

Across assets, simple returns are averaged with the weights. Over time they are compounded geometrically, $\prod_t (1 + r_t) - 1$, by `aggregate_returns`. For log returns pass `method="log"` to both `compute_returns` and `aggregate_returns`.

Stress tests come in two forms: `apply_stress` shifts the mean and scales the volatility of a sample, `historical_scenario` replays the cumulative return of a past period.

## Limitations

- The Christoffersen test only sees dependence between consecutive days.
- The EWMA decay is fixed at 0.94, the RiskMetrics value, not estimated.
- Monte Carlo is Gaussian: for a linear portfolio it converges to the parametric result.
- Weights are constant, which implies daily rebalancing at no cost.
- ES is estimated but not backtested.
