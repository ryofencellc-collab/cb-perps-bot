# Variable screen ("straight math"): pre-registration

Written 2026-12-22 before any feature result was computed.

## Idea
Instead of copying setups, measure whether simple variables predict the next move, correct for the
number of tests, and only build a strategy from what survives.

## Markets and targets
- Gold (XAUUSD 1-minute -> hourly bars, ET clock), 2015-2026. Targets: next 1h, 4h, 24h return.
- Crypto majors, hourly (BTC, ETH, SOL, XRP, LTC, BCH, LINK, DOT, AVAX, DOGE, XLM). Same targets.
- SPY daily (also QQQ, IWM as checks). Targets: next day close-to-close, next overnight
  (close to open), next intraday (open to close).

## Variables
Hourly markets: hour of day (24 buckets), day of week (7), past return over 1/4/24/72/168 hours
(scaled by volatility), 24h/168h volatility ratio, position in 24h and 168h high-low range, distance
from 24h and 168h average (scaled by volatility), volume z-score (24h vs 168h). Alts also: BTC's last 1h
and 4h return.
SPY: past return 1/5/20 days, 2-day RSI, VIX level percentile, VIX/VIX3M, VIX9D/VIX, overnight gap,
day of week, turn of month (last day + first 3 days), distance from 200-day average.

## Test
- Training: through 2022-12-31. Holdout: 2023-01-01 on.
- Continuous variables: rank correlation with the target on non-overlapping samples. Buckets (hour, day):
  mean target in the bucket vs all others (t-test on non-overlapping samples).
- Multiple testing: Benjamini-Hochberg, 5% false discovery rate, across every test in the screen.
- Replication: a survivor must keep the same sign on the holdout.

## Strategy built from survivors (no tuning)
Per market and horizon, forecast = equal-weight sum of each surviving variable's z-score times its
training sign (bucket variables use their training-period mean). Position = forecast clipped to +-1,
rebalanced each horizon, scaled to the market's volatility. Costs: crypto 0.13% per side (Coinbase fee +
slippage); gold 0.45 points per round trip (MGC); SPY 0.02% per side.
Pass bar on the holdout: Sharpe > 0.5 after costs, positive in at least 3 of 4 years.
