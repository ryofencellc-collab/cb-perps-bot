# Gold IFVG study: pre-registration

Written 2026-12-22, before any gold data was downloaded or any result was seen.

## Source
Reddit r/Daytrading post by Current_Heron3284 (Dec 2026). Claimed rules:
1. Gold futures (GC/MGC) only.
2. After the 6pm ET reopen, take the first newly formed 15-minute inversion fair value gap (IFVG).
   The gap may use candles from the previous session, as long as an Asia-session candle completes it.
3. Enter in the direction of the inversion; stop beyond the protected swing (candle body in his example).
4. Take profit at 1:1.
5. One trade per day. No higher-timeframe bias. No trade management (he removed a breakeven-at-68% rule).

Claimed results: Oct +$10k, Nov +$7.4k, Dec +$7.9k (15 trades, 66.7% win rate). His own
year screen shows a 45% loss rate over roughly 59 trades.

## Data
Dukascopy XAUUSD spot gold, 1-minute bid candles, 2015-01-01 to 2026-12-22. Spot gold tracks
GC/MGC closely intraday. Times converted to America/New_York.

## Exact definitions (baseline replica)
- Bars: 15-minute, aligned to the ET clock.
- FVG completed at bar b: bullish if low[b] > high[b-2]; bearish if high[b] < low[b-2]. Bar b must open
  at or after 18:00 ET.
- Inversion: a later bar closes below a bullish FVG's bottom (short) or above a bearish FVG's top (long).
  The first inversion of any FVG formed since 18:00 is the trade; signals allowed until 03:00 ET.
- Entry: close of the inversion bar.
- Stop: beyond the most extreme candle body from the FVG's first candle through the inversion bar, plus 0.1.
- Target: 1R. Forced exit at 16:55 ET if neither is hit.
- Intrabar: 1-minute candles decide stop vs target; if both hit in the same minute, the stop counts.
- Costs per trade (MGC basis): 0.1 entry slippage + 0.15 commission, plus 0.2 extra slippage on stop exits
  (price points; MGC = $10 per point).

## Variations (2,880) to dissect each component
Session start (18:00, 20:00, 03:00, 08:20, 09:30 ET) x timeframe (5, 15, 30 min) x stop
(body, wick, FVG far edge, 1 ATR) x target (0.75, 1, 1.5, 2 R) x breakeven (none, at 50%, at 68% of the way)
x signal window (3h, 9h) x direction (both, with the 50-day trend).

## Honesty rules
- Training: 2015-01-01 to 2022-12-31. Locked holdout: 2023-01-01 to 2026-12-22.
- The baseline replica is fixed above, so it is reported on all years with no selection.
- The "Frankenstein" is chosen using training data only, then run once on the holdout. No re-tuning after.
- Report deflated Sharpe for the best of 2,880 trials.
- Pass bar for the Frankenstein on holdout: average R per trade > 0.05 after costs, profit factor > 1.15,
  and positive in at least 3 of 4 holdout years.

## Amendment (2026-12-22, after seeing the baseline only)
The baseline showed costs dominate tiny stops (median stop under 2 points). Added one component to the
grid: minimum stop size of 0, 10 or 20 basis points of price. Grid is now 8,640 variations. Selection
is still training-only; the holdout rules above are unchanged.
