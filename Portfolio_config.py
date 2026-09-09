from datetime import date
import pandas as pd
 
# Assets
 
tickers= [
    "AAPL",  # Apple
    "MSFT",  # Microsoft
    "NVDA",  # NVIDIA
    "AMZN",  # Amazon
    "GOOGL", # Alphabet
    "META",  # Meta
    "JPM",   # JPMorgan Chase
    "JNJ",   # Johnson & Johnson
    "XOM",   # Exxon Mobil
    "WMT"    # Walmart
]
 
benchmark= '^GSPC'
 
# Weights
 
weights= [0.11,	0.07,	0.08,	0.16,	0.12,	0.06,	0.08,	0.07,	0.11,	0.14]
 
# The date these target weights were calculated. Returns/Weights_Evolution/
# Allocation_Dollars track performance from THIS date forward -- a growing
# "since inception" window, not a rolling one. Update this any time you
# recalculate/rebalance your target weights.
PORTFOLIO_INCEPTION_DATE = "2026-09-04"
 
# Dates
 
end_date= str(date.today())
start_date= str((date.today() - pd.tseries.offsets.BDay(253)).date()) # The back looking is of 253 days
 
# RiskFree_rate
 
end= str(date.today())
start= str((date.today() - pd.tseries.offsets.BDay(5)).date())
 
url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10&cosd={start}&coed={end}"
 
df = pd.read_csv(url, index_col='observation_date', parse_dates=True, na_values='.')
df.dropna(inplace=True)
 
rf = df.tail(1).values/100
 
# CVaR/VaR_level
 
VaR_level= 0.05
 
# Periods per year
 
ppy= 252
 
# Notional starting portfolio value, used only to express "allocation
# evolution in dollars" in real currency units.
INITIAL_VALUE = 10_000
 
# Where daily_metrics.py writes its CSV outputs. "." means the same folder
# as the script itself.
OUTPUT_DIR = "."
 
# Checks
 
weights_SERIES = pd.Series(weights, index=tickers)
assert len(tickers) == len(weights), "tickers and weights must be the same length"
assert abs(sum(weights) - 1.0) < 1e-6, "weights must sum to 1.0"