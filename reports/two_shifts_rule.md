# Two shifts on QQQ (frozen Dec 26 2026)
**Day shift, long or short, flat by 16:00 ET.** For each minute, normal move = average of |price / open - 1| at that minute over the last 14 days.
Upper line = max(open, prior close) x (1 + normal move). Lower line = min(open, prior close) x (1 - normal move). VWAP from 09:30.
At 10:00, 10:30 ... 15:30: above both the upper line and VWAP = long. Below both the lower line and VWAP = short. Otherwise flat. Fill at the next minute.
Size = 2% / 14-day daily volatility, max 2x. (Zarattini, Aziz, Barbon 2024.)
**Night shift.** Buy at the close, sell at 09:31. Size = 2% / 14-day daily volatility, max 1x. No borrowing. Not over breaks longer than 5 days.
| Real QQQ, Feb 2017 - Dec 2026, 0.5 bp a side | ROI a year | worst drop | average week on $10,000 | 2026 |
|---|---|---|---|---|
| Two shifts | 31.8% | -17% | $54 | +21% |
| Double cost and one minute late by day | 22.1% | -20% | $40 | +16% |
| Since the day rule was published (May 2024) | 26% | | | |
| Hold QQQ | 19.6% | -35% | $38 | +11% |
Weak spots: 2022 -4%; longest wait for a new high 243 trading days; the pair was put together after seeing both work since 2015; S&P version only 13.5%;
extra beyond QQQ since publication t 1.9; needs a margin account that allows intraday shorting; taxes not included.
## Paper marks (set before day 1, Dec 28 2026, 60 trading days, $10,000)
PASS: ends above -4.1% (the 1-in-20 bad 60-day result in the test) and no missed day. STOP: down 20% from its high, or two days of missing data in a row.
Sixty days cannot prove the return: the test itself lost money in 17% of 60-day stretches.

## Bigger size, paper traded alongside (added Dec 26 2026, before day 1)
Same signals. Day size 3% / volatility, max 3x. Night 3% / volatility, max 1.5x, borrowing at Fed funds + 1.5%.
Test on real QQQ 2017-2026: 47%/yr, worst drop 25%, average week $78 per $10,000 (2026: $51). Double cost and a minute late: 31%/yr, drop 29%, $56 (2026: $40).
PASS above -7% after 60 days. STOP: down 30% from its high.
