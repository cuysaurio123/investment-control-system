"""
daily_metrics.py - Investment Control System daily run.
 
What this does, step by step:
1. Pulls live prices for your tickers + benchmark via yfinance
2. Computes a buy-and-hold drift simulation from your target weights
   (Portfolio_config.py) over the configured lookback window --
   this is what produces the "weights evolution" and "dollar allocation
   evolution" series, since a fixed-weight portfolio drifts on its own
   as assets move at different rates without rebalancing.
3. Computes portfolio + benchmark return series
4. Computes the requested risk/return metrics using your own
   Investment_tools.py functions
5. Saves everything to CSV files:
   - returns_series.csv       (portfolio vs benchmark daily returns, full window - overwritten each run)
   - weights_evolution.csv    (drifted weight % per asset over time - overwritten each run)
   - allocation_dollars.csv   (drifted dollar value per asset over time - overwritten each run)
   - metrics_history.csv      (one row appended per day - this is your growing log)
 
Assumptions made (change these if they don't match what you want):
- INITIAL_VALUE: notional starting portfolio value used only to express
  "allocation evolution in dollars" in real currency units. Change it
  to match your actual invested amount.
- ENC, ENCB, and risk contributions are computed on your TARGET weights
  (Portfolio_config.weights), not the drifted/current weights -- this
  reflects the risk profile of your intended portfolio design. If you'd
  rather see these based on today's actual (drifted) allocation, that's
  an easy swap -- just ask.
- Covariance for risk contributions uses Ledoit-Wolf shrinkage (per your
  snippet). The constant-correlation shrinkage estimator (shrinkage_cov)
  is also computed and saved for comparison, but isn't the one driving
  the risk contribution numbers.
"""
 
import os
from datetime import date
 
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.covariance import LedoitWolf
 
import Investment_tools as it
import Portfolio_config as cfg
 
# --- Assumptions / local settings (not in Portfolio_config.py) ---
INITIAL_VALUE = 10_000  # notional starting portfolio value, for the $ allocation view
OUTPUT_DIR = "."         # change if you want outputs in a subfolder, e.g. "data/"
 
 
def get_risk_free_rate():
    """
    Safely extract a single annualized, decimal risk-free rate from
    Portfolio_config.rf.
 
    Handles two real bugs in the current Portfolio_config.py:
    - rf comes from FRED's DGS10 as a PERCENT (e.g. 4.28 meaning 4.28%),
      so it needs /100 to become a decimal (0.0428) usable by sharpe_ratio().
    - the FRED fetch window is only 1 business day wide, so on weekends/
      holidays it can come back empty. If that happens, fall back to a
      conservative default rather than crashing the whole daily run.
    """
    try:
        rf_values = np.ravel(cfg.rf)
        if rf_values.size == 0:
            raise ValueError("Empty risk-free series from FRED")
        return float(rf_values[-1]) / 100.0
    except Exception as e:
        fallback = 0.04
        print(f"[WARN] Could not read risk-free rate ({e}). Using fallback {fallback:.2%}.")
        return fallback


def fetch_prices(tickers, benchmark, start, end):
    """Download adjusted close prices for tickers + benchmark."""
    all_symbols = tickers + [benchmark]
    print(f"Fetching prices for {', '.join(all_symbols)} from {start} to {end}")
    data = yf.download(all_symbols, start=start, end=end, auto_adjust=True, progress=False)
 
    prices = data["Close"]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame()
 
    prices = prices.dropna(how="all")
    missing = [s for s in all_symbols if s not in prices.columns]
    if missing:
        raise ValueError(f"yfinance did not return data for: {missing}")
 
    return prices

 
def compute_drift(prices, tickers, weights_series, initial_value):
    """
    Simulate a buy-and-hold portfolio starting at target weights.
    Returns: asset_returns, portfolio_returns, drifted_weights_pct, asset_value_usd
    """
    returns = prices[tickers].pct_change().dropna()
    first_date = prices.index[0]
 
    growth = (1 + returns).cumprod()
    baseline = pd.DataFrame(
        [np.ones(len(tickers))], index=[first_date], columns=tickers
    )
    growth = pd.concat([baseline, growth])
 
    w0 = weights_series.reindex(tickers)
    asset_value = growth.mul(w0, axis=1) * initial_value
    portfolio_value = asset_value.sum(axis=1)
    drifted_weights_pct = asset_value.div(portfolio_value, axis=0) * 100
 
    portfolio_returns = portfolio_value.pct_change().dropna()
    portfolio_returns.name = "portfolio"
 
    return returns, portfolio_returns, drifted_weights_pct, asset_value
 
 
def compute_metrics(asset_returns, portfolio_returns, weights_series, rf_decimal, ppy, var_level):
    """Compute all requested scalar metrics using Investment_tools.py functions."""
 
    # --- Diversification metrics (based on TARGET weights) ---
    enc_val = it.enc(weights_series)
    encb_val = it.encb(asset_returns, weights_series)
    enb_result = it.effective_number_of_bets(asset_returns, weights_series)
    diversification_ratio = enb_result["diversification_ratio"]
 
    # --- Covariance + risk contribution (Ledoit-Wolf, per requested structure) ---
    LW_parameters = LedoitWolf().fit(asset_returns.values)
    covar_lw = pd.DataFrame(
        LW_parameters.covariance_, index=asset_returns.columns, columns=asset_returns.columns
    )
    covar_shrinkage = it.shrinkage_cov(asset_returns, 0.5)  # kept for comparison/logging
 
    risk_contributions = it.risk_cont(weights_series, covar_lw)
 
    # --- Return/risk metrics on the portfolio return series ---
    annual_ret = it.annual_return(portfolio_returns, ppy)
    annual_vol = it.annual_vol(portfolio_returns, ppy)
    skew = it.skewness(portfolio_returns)
    kurt = it.kurtosis(portfolio_returns)
    cf_var = it.Gauss_VaR(portfolio_returns, var_level, modified=True)
    hist_cvar = it.CVaR(portfolio_returns, var_level, method="historic")
    sharpe = it.sharpe_ratio(portfolio_returns, rf_decimal, ppy)
 
    metrics = {
        "date": date.today().isoformat(),
        "ENC": enc_val,
        "ENCB": encb_val,
        "annual_return": annual_ret,
        "annual_volatility": annual_vol,
        "skewness": skew,
        "kurtosis": kurt,
        "cornish_fisher_VaR_5pct": cf_var,
        "historical_CVaR_5pct": hist_cvar,
        "sharpe_ratio": sharpe,
        "diversification_ratio_ENB": diversification_ratio,
        "risk_free_rate_used": rf_decimal,
    }
    # Add one column per asset's risk contribution, e.g. "RC_AAPL"
    for ticker, rc in risk_contributions.items():
        metrics[f"RC_{ticker}"] = rc
 
    return metrics, covar_lw, covar_shrinkage
 
 
def save_outputs(portfolio_returns, benchmark_returns, drifted_weights_pct, asset_value, metrics_row):
    # 1. Return series (portfolio vs benchmark) - overwritten with latest window each run
    returns_df = pd.concat([portfolio_returns, benchmark_returns], axis=1).dropna()
    returns_df.to_csv(os.path.join(OUTPUT_DIR, "returns_series.csv"))
 
    # 2. Weights evolution (%) - overwritten with latest window each run
    drifted_weights_pct.to_csv(os.path.join(OUTPUT_DIR, "weights_evolution.csv"))
 
    # 3. Allocation evolution ($) - overwritten with latest window each run
    asset_value.to_csv(os.path.join(OUTPUT_DIR, "allocation_dollars.csv"))
 
    # 4. Metrics history - appended, one row per day
    metrics_path = os.path.join(OUTPUT_DIR, "metrics_history.csv")
    metrics_df = pd.DataFrame([metrics_row])
    file_exists = os.path.isfile(metrics_path)
    metrics_df.to_csv(metrics_path, mode="a", header=not file_exists, index=False)
 
    print("\nSaved:")
    print("  returns_series.csv     (portfolio vs benchmark returns)")
    print("  weights_evolution.csv  (drifted weights, %)")
    print("  allocation_dollars.csv (drifted allocation, $)")
    print("  metrics_history.csv    (appended today's row)")
 
 
def main():
    weights_series = cfg.weights_SERIES
    rf_decimal = get_risk_free_rate()
 
    prices = fetch_prices(cfg.tickers, cfg.benchmark, cfg.start_date, cfg.end_date)
 
    asset_returns, portfolio_returns, drifted_weights_pct, asset_value = compute_drift(
        prices, cfg.tickers, weights_series, INITIAL_VALUE
    )
    benchmark_returns = prices[cfg.benchmark].pct_change().dropna()
    benchmark_returns.name = "benchmark"
 
    metrics_row, covar_lw, covar_shrinkage = compute_metrics(
        asset_returns, portfolio_returns, weights_series, rf_decimal, cfg.ppy, cfg.VaR_level
    )
 
    save_outputs(portfolio_returns, benchmark_returns, drifted_weights_pct, asset_value, metrics_row)
 
    print("\n--- Today's metrics ---")
    for k, v in metrics_row.items():
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")
 
 
if __name__ == "__main__":
    main()
 