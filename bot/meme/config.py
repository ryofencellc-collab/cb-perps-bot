"""Meme scanner settings. Fixed before any data was seen; change deliberately, not after a bad day."""

USDC = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
SOL = "So11111111111111111111111111111111111111112"
QUOTE_MINTS = {USDC, SOL}

BANKROLL_PER_VARIANT = 100.0      # paper dollars per variant
TRADE_USD = 20.0                  # size per entry
MAX_OPEN = 5

# Costs on top of Jupiter's quote (which already includes pool fees and price impact)
NETWORK_FEE_USD = 0.10            # base + priority fee per swap, conservative
LATENCY_HAIRCUT = 0.01            # 1% worse than quoted, for delay / MEV / quote drift

# Exits, checked every run (runs are ~10 min apart, so gaps are real)
TAKE_PROFIT = 0.40
STOP_LOSS = -0.20
MAX_HOLD_HOURS = 24

# Safety (applies to every variant, including the random control)
MIN_LIQUIDITY_USD = 100_000
MIN_AGE_HOURS = 24
MAX_AGE_DAYS = 120
MAX_RUGCHECK_SCORE = 30           # RugCheck normalised 0-100, higher = riskier
REJECT_RISK_LEVELS = {"danger"}

TRACK_REJECTS_HOURS = 24
MAX_TRACKED_REJECTS = 60
