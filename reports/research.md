# Research report

Generated 2026-12-19T20:04:31.991143+00:00

Out-of-sample walk-forward, 1095 days of 1h data, $1000 start, costs 0.1%/side + 10.0%/yr funding.

| Market | Strategy | Return | Sharpe | Max DD | PF | Trades | Win | +Folds | 2x costs | Gate |
|---|---|---|---|---|---|---|---|---|---|---|
| BTC | donchian | -26.7% | -0.24 | 49.3% | 0.83 | 127 | 26.8% | 37.5% | -72.2% | fail: profit_factor, sharpe, drawdown, consistency, double_costs |
| BTC | ema_trend | 6.0% | 0.35 | 75.1% | 1.03 | 118 | 26.3% | 50.0% | -29.8% | fail: profit_factor, sharpe, drawdown, consistency, double_costs |
| BTC | tsmom | 92.9% | 1.02 | 36.2% | 1.58 | 85 | 30.6% | 62.5% | 41.2% | fail: drawdown |
| BTC | rsi_reversion | 8.4% | 0.55 | 7.0% | 1.29 | 53 | 58.5% | 62.5% | -5.9% | fail: trades, profit_factor, sharpe, double_costs |
| ETH | donchian | 14.0% | 0.37 | 37.7% | 1.08 | 121 | 34.7% | 37.5% | -5.8% | fail: profit_factor, sharpe, drawdown, consistency, double_costs |
| ETH | ema_trend | 106.2% | 1.08 | 33.1% | 1.62 | 112 | 23.2% | 87.5% | 52.1% | fail: drawdown |
| ETH | tsmom | 218.3% | 1.65 | 30.0% | 2.31 | 65 | 36.9% | 75.0% | 121.2% | PASS |
| ETH | rsi_reversion | -10.9% | -0.95 | 16.3% | 0.55 | 36 | 38.9% | 50.0% | -16.1% | fail: trades, profit_factor, sharpe, consistency, double_costs |

## Portfolio (what the bot actually trades: BTC + ETH, $500 each)

| Strategy | Return | Sharpe | Max DD | PF | Trades | +Folds | 2x costs | Gate |
|---|---|---|---|---|---|---|---|---|
| donchian | -37.1% | -0.60 | 42.4% | 0.72 | 146 | 37.5% | -47.6% | fail: profit_factor, sharpe, drawdown, consistency, double_costs |
| ema_trend | 9.0% | 0.33 | 49.1% | 1.07 | 132 | 75.0% | -9.7% | fail: profit_factor, sharpe, drawdown, double_costs |
| tsmom | 140.3% | 1.18 | 35.7% | 1.70 | 149 | 87.5% | 110.5% | fail: drawdown |
| rsi_reversion | 1.8% | 0.15 | 16.1% | 1.05 | 89 | 50.0% | -13.7% | fail: profit_factor, sharpe, consistency, double_costs |

**Strategies cleared for paper trading: 1 market legs**
