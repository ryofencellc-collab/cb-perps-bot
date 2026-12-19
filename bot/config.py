"""All tunable numbers live here. Change these, not the code."""

# Markets: Coinbase US perp-style futures (Coinbase Financial Markets, CFTC regulated).
# Research uses Coinbase spot candles as the price proxy; perps track spot via hourly funding.
MARKETS = {
    "BTC": {"spot_product": "BTC-USD", "contract_size": 0.01, "perp_prefix": "BIP"},
    "ETH": {"spot_product": "ETH-USD", "contract_size": 0.10, "perp_prefix": "ETP"},
}

BAR_SECONDS = 3600            # 1h bars
HISTORY_DAYS = 1095           # 3 years of research data

# --- Costs (deliberately conservative; confirm against your Coinbase fee page) ---
FEE_PER_SIDE = 0.0010         # 0.10% of notional per fill (exchange + FCM + clearing)
SLIPPAGE_PER_SIDE = 0.0003    # 0.03% per fill
FUNDING_APR = 0.10            # assume we always PAY 10%/yr funding on open notional

# --- Account ---
START_EQUITY = 1000.0
MAX_LEVERAGE = 3.0            # notional / equity cap
TARGET_ANNUAL_VOL = 0.40      # vol-targeted sizing

# --- Go-live gate (all must pass on out-of-sample walk-forward data) ---
GATE = {
    "min_trades": 60,
    "min_profit_factor": 1.30,
    "min_sharpe": 1.0,
    "max_drawdown": 0.30,
    "min_positive_fold_share": 0.60,
    "must_survive_double_costs": True,
}

# --- Live safety rails ---
DAILY_LOSS_HALT = 0.10        # stop trading for the day after -10%
TOTAL_DRAWDOWN_HALT = 0.50    # stop the bot entirely after -50% from peak

# --- Paper probation ---
# A near-miss strategy may paper trade (no money at risk). Live trading still requires a full gate pass.
PAPER_PROBATION = ["tsmom"]
