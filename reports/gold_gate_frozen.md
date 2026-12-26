# Frozen rules: gold evening IFVG with gates (written 2026-12-26, before any forward data)

Found by scripts/gold_gates.py (13,642 gates; survived a 5% false-discovery correction on 2015-2022;
positive on 2023-2026; robust to nudged thresholds). Frozen now for a forward test. No changes allowed.

1. Market: gold (GC/MGC). Session starts 18:00 ET and 20:00 ET (each can give one trade per night).
2. Setup: first newly formed 15-minute inversion fair value gap after the session start, signals until 9 hours
   after the start (Reddit rules). Enter at the close of the inversion candle, long or short.
3. Stop: beyond the most extreme candle body from the gap's first candle to the inversion candle, + 0.1.
   Target: 1:1. Out by 16:55 ET.
4. Gates (all must pass, else skip):
   - stop distance >= 0.194% of price
   - stop distance >= 0.152 x the average daily range of the previous 14 sessions
   - entry at or after 16:12 ET (evening)
5. Backtest 2015-2026 (spot gold, MGC costs): 759 trades, 59% wins, +0.134R per trade, positive 11 of 12
   years, max drawdown 11.5R, longest losing streak 9; longs +0.133R, shorts +0.135R.
Forward pass bar (first 100 trades): average >= +0.05R per trade after costs and drawdown <= 15R.

## Family B (added 2026-12-26, before any forward data)
Found by scripts/gold_gates2.py (675,792 gates incl. volume and new variables; survived the correction;
positive 2023-2026; 95% of nudged settings positive in both periods with wick stops).
1. Market/setup: same IFVG, 15-minute, all five session starts (18:00, 20:00, 03:00, 08:20, 09:30 ET),
   stop beyond the most extreme WICK from the gap's first candle to the inversion candle + 0.1. 1:1 target.
2. Gates (all must pass): 14-day average daily range >= 1.40% of price; inversion candle volume >= 1.33x the
   average of the previous 20 candles; price moved >= 0.079 x the 14-day range in the trade's direction over
   the last hour.
3. Backtest 2015-2026: 832 trades, 57% wins, +0.116R per trade (wick), longs +0.066R, shorts +0.157R,
   max drawdown 13.9R. Trades only when gold is volatile (none in 2017-2018).
Exits: bigger targets and breakeven moves did not beat 1:1 reliably on training data, so 1:1 stays.
A+B together (duplicates removed): 1,406 trades (~117/yr), +0.106R per trade, max drawdown 15.7R,
positive 11 of 12 years. Monthly correlation A vs B: 0.24.
