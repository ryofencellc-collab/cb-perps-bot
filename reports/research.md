# Research report

Generated 2026-12-19T19:47:29.169707+00:00

Out-of-sample walk-forward, 1095 days of 1h data, $1000 start, costs 0.1%/side + 10.0%/yr funding.

| Market | Strategy | Return | Sharpe | Max DD | PF | Trades | Win | +Folds | 2x costs | Gate |
|---|---|---|---|---|---|---|---|---|---|---|
| BTC | donchian | -25.9% | -0.23 | 48.2% | 0.84 | 127 | 26.8% | 37.5% | -67.4% | fail: profit_factor, sharpe, drawdown, consistency, double_costs |
| BTC | ema_trend | -19.3% | 0.13 | 75.6% | 0.87 | 116 | 25.9% | 50.0% | -33.3% | fail: profit_factor, sharpe, drawdown, consistency, double_costs |
| BTC | tsmom | 95.1% | 1.02 | 35.0% | 1.54 | 83 | 30.1% | 87.5% | 53.4% | fail: drawdown |
| BTC | rsi_reversion | 8.4% | 0.55 | 7.0% | 1.29 | 53 | 58.5% | 62.5% | -5.9% | fail: trades, profit_factor, sharpe, double_costs |
| ETH | donchian | 13.4% | 0.36 | 37.9% | 1.07 | 121 | 34.7% | 37.5% | -5.1% | fail: profit_factor, sharpe, drawdown, consistency, double_costs |
| ETH | ema_trend | 106.2% | 1.08 | 33.2% | 1.62 | 112 | 23.2% | 87.5% | 50.8% | fail: drawdown |
| ETH | tsmom | 159.1% | 1.39 | 33.9% | 1.84 | 85 | 38.8% | 62.5% | 112.2% | fail: drawdown |
| ETH | rsi_reversion | -10.8% | -0.94 | 16.3% | 0.55 | 35 | 40.0% | 50.0% | -16.0% | fail: trades, profit_factor, sharpe, consistency, double_costs |

## Portfolio (what the bot actually trades: BTC + ETH, $500 each)

| Strategy | Return | Sharpe | Max DD | PF | Trades | +Folds | 2x costs | Gate |
|---|---|---|---|---|---|---|---|---|
| donchian | -37.3% | -0.61 | 42.6% | 0.72 | 145 | 37.5% | -43.6% | fail: profit_factor, sharpe, drawdown, consistency, double_costs |
| ema_trend | 10.1% | 0.34 | 49.2% | 1.08 | 132 | 75.0% | -10.2% | fail: profit_factor, sharpe, drawdown, double_costs |
| tsmom | 130.6% | 1.19 | 32.0% | 1.63 | 165 | 75.0% | 80.5% | fail: drawdown |
| rsi_reversion | 1.9% | 0.15 | 16.1% | 1.05 | 88 | 50.0% | -13.6% | fail: profit_factor, sharpe, consistency, double_costs |

**Strategies cleared for paper trading: 0 market legs**
