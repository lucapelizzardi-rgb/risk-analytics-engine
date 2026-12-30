"""Risk report on real data: VaR and ES, out-of-sample backtest, stress test."""
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from risk_engine.backtesting import christoffersen_test, kupiec_test, rolling_var
from risk_engine.monte_carlo import monte_carlo_es, monte_carlo_var
from risk_engine.portfolio import portfolio_returns
from risk_engine.stress import apply_stress, historical_scenario
from risk_engine.var import (
    cornish_fisher_var,
    ewma_var,
    historical_es,
    historical_var,
    parametric_es,
    parametric_var,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "5_Industry_Portfolios_daily_CSV.zip"
CHART = ROOT / "docs" / "var_backtest.png"
URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/" + DATA.name

WINDOW = 500  # about two years
MODELS = {
    "Historical": historical_var,
    "Parametric": parametric_var,
    "Cornish-Fisher": cornish_fisher_var,
    "EWMA": ewma_var,
}


def load_returns():
    # download once
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        DATA.write_bytes(urlopen(URL, timeout=60).read())

    with zipfile.ZipFile(DATA) as archive:
        text = archive.read(archive.namelist()[0]).decode("latin-1").replace("\r\n", "\n")

    # first table of the file: value-weighted daily returns, in percent
    table = text[text.index("\n,") + 1 :].split("\n\n")[0]
    returns = pd.read_csv(io.StringIO(table), index_col=0, na_values=["-99.99", "-999"]) / 100
    returns.index = pd.to_datetime(returns.index.astype(str))
    return returns.loc["2000":"2025"]


def backtest(returns, alpha):
    rows = []
    for name, model in MODELS.items():
        var = rolling_var(returns, model, WINDOW, alpha)
        tested = returns.loc[var.index]
        rows.append({
            "Model": name,
            "Level": f"{alpha:.0%}",
            "Expected": round(len(var) * (1 - alpha), 1),
            "Violations": (-tested > var).sum(),
            "Kupiec p": f"{kupiec_test(tested, var, alpha)[1]:.2g}",
            "Christoffersen p": f"{christoffersen_test(tested, var)[1]:.2g}",
        })
    return pd.DataFrame(rows)


def plot(returns):
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    for name, color in [("Historical", "#257de0"), ("EWMA", "#f47230")]:
        var = rolling_var(returns, MODELS[name], WINDOW, 0.99)
        ax.plot(-var, color=color, linewidth=1.2, label=f"{name} VaR 99%", zorder=3)
    ax.plot(returns.loc[var.index], color="#b5b5b5", linewidth=0.6, label="Daily return")

    ax.set_title("EWMA follows volatility, the historical VaR lags behind", loc="left")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color="#e6e6e6")
    ax.spines[:].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, frameon=False)
    CHART.parent.mkdir(exist_ok=True)
    fig.savefig(CHART, bbox_inches="tight")


def main():
    # equal weights, rebalanced daily
    assets = load_returns()
    weights = pd.Series(0.2, index=assets.columns)
    returns = portfolio_returns(assets, weights)
    print(f"Five US industry portfolios, {returns.index[0]:%Y-%m-%d} to {returns.index[-1]:%Y-%m-%d}")

    # 1. VaR and ES today
    last = returns.iloc[-WINDOW:]
    mc = (assets.iloc[-WINDOW:], weights, 0.99, 100_000, 42)
    today = {f"{name} VaR": model(last) for name, model in MODELS.items()}
    today |= {"Monte Carlo VaR": monte_carlo_var(*mc), "Historical ES": historical_es(last)}
    today |= {"Parametric ES": parametric_es(last), "Monte Carlo ES": monte_carlo_es(*mc)}
    print("\n1-day risk at 99%, last 500 days")
    print(pd.Series(today).map("{:.2%}".format).to_string())

    # 2. backtest: each day is predicted with the 500 days before it
    print("\nOut-of-sample backtest")
    print(pd.concat([backtest(returns, 0.95), backtest(returns, 0.99)]).to_string(index=False))

    # 3. stress test
    print("\nStress test")
    print(f"Lehman, 15 Sep - 20 Nov 2008    {historical_scenario(returns, '2008-09-15', '2008-11-20'):.2%}")
    print(f"Covid-19, 20 Feb - 23 Mar 2020  {historical_scenario(returns, '2020-02-20', '2020-03-23'):.2%}")
    print(f"Historical VaR, volatility x2   {historical_var(pd.Series(apply_stress(last, shock_vol=2))):.2%}")

    plot(returns)


if __name__ == "__main__":
    main()
