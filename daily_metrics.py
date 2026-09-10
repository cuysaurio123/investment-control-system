"""
daily_metrics.py - Investment Control System daily run.
 
This script uses TWO SEPARATE DATE WINDOWS, for two different purposes:
 
1. SINCE-INCEPTION window (PORTFOLIO_INCEPTION_DATE -> today, grows by one
   day every run). Feeds the performance-tracking outputs, now built from
   an actual TRANSACTION LEDGER (a "Transactions" tab in the Google Sheet
   you edit by hand: Date, Ticker, Action [Buy/Sell], Amount_USD):
   - returns_series.csv / "Returns" tab        (portfolio vs benchmark returns + cumulative growth)
   - weights_evolution.csv / "Weights_Evolution" tab (REAL weight %, from actual holdings)
   - allocation_dollars.csv / "Allocation_Dollars" tab (REAL $ per asset, from actual holdings)
 
   WHY A TRANSACTION LEDGER: a fixed-weight buy-and-hold simulation can't
   handle money added or removed over time. This script instead reconstructs
   how many shares of each ticker you actually hold, on every day, by
   replaying every transaction (your initial funding at inception, plus
   anything you log later -- pro-rata deposits, targeted single-asset
   purchases, sales, all handled identically since it's just replaying
   dollar amounts converted to shares at that day's price).
 
   Portfolio returns use a TIME-WEIGHTED RETURN (TWR) calculation, which
   backs out the day's net cash flow before computing that day's return.
   Without this, a $3,000 deposit would show up as a fake 30% "gain" on
   the day it happened, even though nothing about your investments changed.
 
2. ROLLING window (~253 trading days trailing, from Portfolio_config.py,
   fixed length that slides forward each day). Feeds ONLY the risk/return
   metrics:
   - metrics_history.csv / "Metrics_History" tab (ENC, ENCB, Sharpe, VaR,
     CVaR, risk contributions, etc. -- one row appended per day)
   A fixed-length trailing window is used here deliberately, to avoid the
   non-stationarity bias of estimating volatility/covariance/VaR off a
   tiny, ever-growing since-inception sample.
 
Assumptions made (change these if they don't match what you want):
- PORTFOLIO_INCEPTION_DATE: the date of your initial funding. Portfolio_config's
  weights/INITIAL_VALUE are used to build the implicit "day 0" buy transactions.
- ENC, ENCB, risk contributions, and the rolling metrics all use your
  CURRENT ACTUAL weights (today's real holdings, from the transaction
  ledger) -- not the original static target weights. This matters once
  you start making targeted purchases that shift your real allocation
  away from the original design.
- The "Transactions" tab must have exactly these column headers:
  Date, Ticker, Action, Amount_USD. Action must be "Buy" or "Sell"
  (case-insensitive). If the tab doesn't exist yet, only your inception
  funding is used (no manual transactions).
- Covariance for risk contributions uses Ledoit-Wolf shrinkage (per your
  snippet). The constant-correlation shrinkage estimator (shrinkage_cov)
  is also computed for comparison, but isn't the one driving the risk
  contribution numbers.
"""
 
import os
from datetime import date
 
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.covariance import LedoitWolf
import gspread
from google.oauth2.service_account import Credentials
 
import Investment_tools as it
import Portfolio_config as cfg
 
# --- Google Sheets settings (these stay here, not config -- they're about
# HOW results get delivered, not what the portfolio itself is) ---
GOOGLE_SHEET_ID = "1BM3q4bVwzgfLDo-BYfKyfi-O1j3izU5U5VL9X03YQM4"
GOOGLE_CREDENTIALS_FILE = "gcp_credentials.json"  # written by the GitHub Actions workflow
GOOGLE_SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]
TRANSACTIONS_TAB_NAME = "Transactions"  # columns: Date, Ticker, Action, Amount_USD
 
 
def get_gspread_client():
    """
    Authenticate once and return an open Spreadsheet handle, or None if
    credentials aren't available (e.g. running locally without the file).
    """
    if not os.path.isfile(GOOGLE_CREDENTIALS_FILE):
        return None
    creds = Credentials.from_service_account_file(GOOGLE_CREDENTIALS_FILE, scopes=GOOGLE_SCOPES)
    gc = gspread.authorize(creds)
    return gc.open_by_key(GOOGLE_SHEET_ID)
 
 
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
 
 
def build_inception_transactions(cfg_module):
    """
    Your initial funding, expressed as a batch of Buy transactions -- one
    per ticker, sized by your target weights * INITIAL_VALUE, dated at
    PORTFOLIO_INCEPTION_DATE. This is what "day 0" holdings are built from.
    """
    rows = []
    for ticker, w in zip(cfg_module.tickers, cfg_module.weights):
        rows.append({
            "Date": pd.Timestamp(cfg_module.PORTFOLIO_INCEPTION_DATE),
            "Ticker": ticker,
            "Action": "Buy",
            "Amount_USD": w * cfg_module.INITIAL_VALUE,
        })
    return pd.DataFrame(rows)
 
 
def fetch_transactions_from_sheet(spreadsheet, valid_tickers):
    """
    Read manually-logged transactions from the "Transactions" tab.
    Returns an empty DataFrame (same columns) if the tab doesn't exist yet
    or has no valid rows -- this is not an error, just means no manual
    transactions have been logged beyond the initial funding.
    """
    columns = ["Date", "Ticker", "Action", "Amount_USD"]
    if spreadsheet is None:
        return pd.DataFrame(columns=columns)
 
    try:
        ws = spreadsheet.worksheet(TRANSACTIONS_TAB_NAME)
    except gspread.WorksheetNotFound:
        print(f"[INFO] No '{TRANSACTIONS_TAB_NAME}' tab found -- using inception funding only.")
        return pd.DataFrame(columns=columns)
 
    records = ws.get_all_records()
    if not records:
        return pd.DataFrame(columns=columns)
 
    df = pd.DataFrame(records)
    missing_cols = [c for c in columns if c not in df.columns]
    if missing_cols:
        print(f"[WARN] Transactions tab is missing columns {missing_cols} -- ignoring manual transactions.")
        return pd.DataFrame(columns=columns)
 
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Amount_USD"] = pd.to_numeric(df["Amount_USD"], errors="coerce")
    df["Action"] = df["Action"].astype(str).str.strip().str.capitalize()
 
    valid_mask = (
        df["Date"].notna()
        & df["Amount_USD"].notna()
        & df["Action"].isin(["Buy", "Sell"])
        & df["Ticker"].isin(valid_tickers)
    )
    n_dropped = (~valid_mask).sum()
    if n_dropped > 0:
        print(f"[WARN] Dropped {n_dropped} malformed/invalid row(s) from Transactions tab.")
 
    return df.loc[valid_mask, columns].reset_index(drop=True)
 
 
def compute_holdings_from_transactions(prices, transactions_df, tickers):
    """
    Reconstruct actual daily holdings from a transaction history.
 
    For each transaction, converts its dollar amount to shares using the
    price on its effective date (the next available trading day on/after
    the logged date), then builds a running (cumulative) share count per
    ticker, valued at each day's price.
 
    Returns:
        asset_value   -- DataFrame (date x ticker), $ value held per ticker
        weights_pct   -- DataFrame (date x ticker), % of portfolio per ticker
        total_value   -- Series, total portfolio $ value per day
        daily_cashflow -- Series, net external $ added(+)/removed(-) per day
    """
    trading_days = prices.index
    share_deltas = pd.DataFrame(0.0, index=trading_days, columns=tickers)
    cashflow = pd.Series(0.0, index=trading_days)
 
    for _, tx in transactions_df.iterrows():
        ticker = tx["Ticker"]
        if ticker not in tickers:
            continue
        # Effective date = next available trading day on/after the logged date
        eligible_days = trading_days[trading_days >= tx["Date"]]
        if len(eligible_days) == 0:
            print(f"[WARN] Transaction on {tx['Date'].date()} for {ticker} is beyond "
                  f"available price data -- skipped (will apply once prices catch up).")
            continue
        effective_date = eligible_days[0]
        price_that_day = prices.loc[effective_date, ticker]
        sign = 1 if tx["Action"] == "Buy" else -1
        shares = sign * (tx["Amount_USD"] / price_that_day)
 
        share_deltas.loc[effective_date, ticker] += shares
        cashflow.loc[effective_date] += sign * tx["Amount_USD"]
 
    shares_held = share_deltas.cumsum()
    asset_value = shares_held * prices[tickers]
    total_value = asset_value.sum(axis=1)
    weights_pct = asset_value.div(total_value, axis=0) * 100
 
    return asset_value, weights_pct, total_value, cashflow
 
 
def compute_twr_returns(total_value, daily_cashflow):
    """
    Time-Weighted Return: backs out each day's net external cash flow
    before computing that day's return, so deposits/withdrawals don't
    distort the return series. r_t = (V_t - CF_t) / V_(t-1) - 1
 
    The very first day (inception funding itself) has no prior value to
    compare against, so it's excluded -- returns start from day 2 onward.
    """
    adjusted = total_value - daily_cashflow
    prior_value = total_value.shift(1)
    returns = (adjusted / prior_value) - 1
    returns = returns.dropna()
    returns.name = "portfolio"
    return returns
 
 
def compute_metrics(asset_returns, portfolio_returns, weights_series, rf_decimal, ppy, var_level):
    """
    Compute all requested scalar metrics using Investment_tools.py functions.
 
    IMPORTANT: asset_returns/portfolio_returns here should be the ROLLING
    ~253-day trailing window (cfg.start_date to cfg.end_date), NOT the
    since-inception series. A short since-inception sample (a handful of
    days right after setting new weights) is too small and non-stationary
    to estimate covariance, VaR, or volatility reliably -- the rolling
    window exists specifically to avoid that bias.
    """
 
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
        "Date": date.today().isoformat(),
        "ENC": round(enc_val, 4),
        "ENCB": round(encb_val, 4),
        "annual_return": round(annual_ret, 6),
        "annual_volatility": round(annual_vol, 6),
        "skewness": round(skew, 4),
        "kurtosis": round(kurt, 4),
        "cornish_fisher_VaR_5pct": round(cf_var, 6),
        "historical_CVaR_5pct": round(hist_cvar, 6),
        "sharpe_ratio": round(sharpe, 4),
        "diversification_ratio_ENB": round(diversification_ratio, 4),
        "risk_free_rate_used": round(rf_decimal, 6),
    }
    # Add one column per asset's risk contribution, e.g. "RC_AAPL"
    for ticker, rc in risk_contributions.items():
        metrics[f"RC_{ticker}"] = round(rc, 4)
 
    return metrics, covar_lw, covar_shrinkage
 
 
def save_outputs(returns_df, weights_pct, asset_value, metrics_row):
    # 1. Return series (portfolio vs benchmark + cumulative growth) - overwritten with latest window each run
    returns_df.to_csv(os.path.join(cfg.OUTPUT_DIR, "returns_series.csv"))
 
    # 2. Weights evolution (%, from real holdings) - overwritten with latest window each run
    weights_pct.to_csv(os.path.join(cfg.OUTPUT_DIR, "weights_evolution.csv"))
 
    # 3. Allocation evolution ($, from real holdings) - overwritten with latest window each run
    asset_value.to_csv(os.path.join(cfg.OUTPUT_DIR, "allocation_dollars.csv"))
 
    # 4. Metrics history - appended, one row per day
    metrics_path = os.path.join(cfg.OUTPUT_DIR, "metrics_history.csv")
    metrics_df = pd.DataFrame([metrics_row])
    file_exists = os.path.isfile(metrics_path)
    metrics_df.to_csv(metrics_path, mode="a", header=not file_exists, index=False)
 
    print("\nSaved:")
    print("  returns_series.csv     (portfolio vs benchmark returns + cumulative growth)")
    print("  weights_evolution.csv  (real weights, %, from transaction ledger)")
    print("  allocation_dollars.csv (real allocation, $, from transaction ledger)")
    print("  metrics_history.csv    (appended today's row)")
 
 
def _write_dataframe_to_tab(spreadsheet, tab_name, df, index_label="Date"):
    """
    Overwrite a worksheet tab with the full contents of df.
    Used for the three time-series views (returns, weights, allocation) --
    these are small windows (~253 rows) so a full overwrite each day is fine
    and avoids any duplicate-row bugs.
    """
    df_out = df.copy()
    df_out.index.name = index_label
    df_out = df_out.reset_index()
    # Dates and floats both convert cleanly to strings for the Sheets API
    df_out[index_label] = df_out[index_label].astype(str)
 
    try:
        ws = spreadsheet.worksheet(tab_name)
        ws.clear()
    except gspread.WorksheetNotFound:
        ws = spreadsheet.add_worksheet(
            title=tab_name, rows=str(len(df_out) + 10), cols=str(len(df_out.columns) + 2)
        )
 
    values = [df_out.columns.tolist()] + df_out.values.tolist()
    ws.update(values)
 
 
def _append_metrics_row(spreadsheet, tab_name, metrics_row):
    """
    Append today's metrics as one new row. This tab is the growing history log,
    unlike the other tabs which get overwritten with the latest window each day.
    """
    try:
        ws = spreadsheet.worksheet(tab_name)
    except gspread.WorksheetNotFound:
        ws = spreadsheet.add_worksheet(title=tab_name, rows="1000", cols=str(len(metrics_row) + 5))
 
    # NOTE: on a freshly created worksheet, get_all_values() returns a full
    # grid of blank-string rows (sized to the rows= we requested), which is
    # never "empty" in a boolean sense -- that silently skipped the header
    # write before. Checking cell A1 specifically is the reliable way to
    # detect a genuinely blank sheet.
    header_cell = ws.acell("A1").value
    if not header_cell:
        ws.append_row(list(metrics_row.keys()))
 
    ws.append_row([str(v) for v in metrics_row.values()])
 
 
def push_to_google_sheets(spreadsheet, returns_df, weights_pct, asset_value, metrics_row):
    """
    Push to the Google Sheet, so Looker Studio always reflects today's run
    without any manual step.
    """
    if spreadsheet is None:
        print(f"[WARN] {GOOGLE_CREDENTIALS_FILE} not found -- skipping Google Sheets push.")
        return
 
    try:
        _write_dataframe_to_tab(spreadsheet, "Returns", returns_df)
        _write_dataframe_to_tab(spreadsheet, "Weights_Evolution", weights_pct)
        _write_dataframe_to_tab(spreadsheet, "Allocation_Dollars", asset_value)
        _append_metrics_row(spreadsheet, "Metrics_History", metrics_row)
 
        print("Pushed 4 tabs to Google Sheets successfully.")
    except Exception as e:
        # Don't crash the whole run over a Sheets hiccup -- the CSVs already
        # saved locally/to the repo are the source of truth either way.
        print(f"[WARN] Google Sheets push failed: {e}")
 
 
def main():
    rf_decimal = get_risk_free_rate()
 
    inception_date = pd.Timestamp(cfg.PORTFOLIO_INCEPTION_DATE)
    rolling_start_date = pd.Timestamp(cfg.start_date)
 
    # Fetch far back enough to cover BOTH windows in one call: whichever
    # started earlier -- the fixed rolling lookback, or your portfolio's
    # actual inception date (in case inception is more than ~253 days ago).
    fetch_start_date = min(inception_date, rolling_start_date).strftime("%Y-%m-%d")
    prices = fetch_prices(cfg.tickers, cfg.benchmark, fetch_start_date, cfg.end_date)
 
    # --- Read transaction ledger (inception funding + anything logged since) ---
    spreadsheet = get_gspread_client()
    inception_tx = build_inception_transactions(cfg)
    manual_tx = fetch_transactions_from_sheet(spreadsheet, cfg.tickers)
    all_transactions = pd.concat([inception_tx, manual_tx], ignore_index=True).sort_values("Date")
 
    # --- Reconstruct REAL holdings from the transaction ledger ---
    prices_since_inception = prices.loc[inception_date:]
    asset_value, weights_pct, total_value, daily_cashflow = compute_holdings_from_transactions(
        prices_since_inception, all_transactions, cfg.tickers
    )
    portfolio_returns_si = compute_twr_returns(total_value, daily_cashflow)
    benchmark_returns_si = prices_since_inception[cfg.benchmark].pct_change().dropna()
    benchmark_returns_si.name = "benchmark"
 
    # Current ACTUAL weights (today's real holdings) -- used for all risk
    # metrics below, since targeted purchases can shift you away from the
    # original target weights in Portfolio_config.py.
    current_weights_series = (weights_pct.iloc[-1] / 100).reindex(cfg.tickers)
 
    # --- Window 1: ROLLING (fixed ~253-day trailing length) ---
    # Used only for risk/return METRICS (Tab 4), applying CURRENT actual
    # weights to the rolling window's asset returns.
    prices_rolling = prices.loc[rolling_start_date:]
    rolling_asset_returns = prices_rolling[cfg.tickers].pct_change().dropna()
    rolling_portfolio_returns = rolling_asset_returns.dot(current_weights_series)
    rolling_portfolio_returns.name = "portfolio_rolling"
 
    metrics_row, covar_lw, covar_shrinkage = compute_metrics(
        rolling_asset_returns, rolling_portfolio_returns, current_weights_series, rf_decimal, cfg.ppy, cfg.VaR_level
    )
 
    # Round the tracking views for readability (6dp for returns, 2dp for
    # weights/dollars -- these get displayed directly, unlike raw returns).
    portfolio_returns_si = portfolio_returns_si.round(6)
    benchmark_returns_si = benchmark_returns_si.round(6)
    weights_pct = weights_pct.round(2)
    asset_value = asset_value.round(2)
 
    returns_df = pd.concat([portfolio_returns_si, benchmark_returns_si], axis=1).dropna()
 
    # Compound growth: how $1 invested at inception would have grown, for
    # portfolio (TWR-based, cash-flow-neutral) and benchmark separately.
    returns_df["portfolio_cumulative_growth"] = (1 + returns_df["portfolio"]).cumprod().round(6)
    returns_df["benchmark_cumulative_growth"] = (1 + returns_df["benchmark"]).cumprod().round(6)
 
    save_outputs(returns_df, weights_pct, asset_value, metrics_row)
 
    push_to_google_sheets(spreadsheet, returns_df, weights_pct, asset_value, metrics_row)
 
    print("\n--- Today's metrics (rolling ~253-day window, current actual weights) ---")
    for k, v in metrics_row.items():
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")
    print(f"\nSince-inception tracking window: {cfg.PORTFOLIO_INCEPTION_DATE} -> {cfg.end_date} "
          f"({len(returns_df)} trading days so far)")
    print(f"Current actual weights: {dict(current_weights_series.round(4))}")
 
 
if __name__ == "__main__":
    main()