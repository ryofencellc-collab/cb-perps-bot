# Million-strategy search: pre-registration

Written 2026-12-22 before any result.

- Markets (daily): 10 coins (BTC ETH SOL XRP LTC BCH LINK DOT AVAX DOGE), spot gold, SPY QQQ IWM TLT IEF and
  9 sector ETFs. Costs per side: crypto 0.13%, ETFs 0.02%, gold 0.01%.
- 42 base signals (-1/0/+1, from data up to the close): momentum 2-250d, price vs average 5-200d, average
  crosses, RSI(2) 10/90 and 20/80, RSI(14) 30/70, Bollinger z +-1 and +-2, Donchian breakouts 10/20/55,
  day of week, turn of month, low vs high volatility, 2-4 day down and up streaks, near 52-week high.
- A strategy: one signal, or two that must agree (AND), each possibly flipped; held 1, 3, 5 or 10 days after
  it fires; long-only, short-only or both. Position taken at the close, earns the next day.
- Training: through 2022-12-31. Holdout: 2023-01-01 on. Minimum 100 active training days.
- Pass: Benjamini-Hochberg 5% on training t-stats across every strategy tried; then holdout Sharpe > 0.5
  after costs AND above the market's buy-and-hold Sharpe over the same holdout (so a long-only strategy
  in a bull market does not count just for being long).
