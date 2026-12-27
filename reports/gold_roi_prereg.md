# Gold: return on capital with capped losses (written Dec 26 before running)
Clue (found in the previous round, so not independent): selling 1sd/2sd calls lost 3% of risk a month. Mirror: buy options with the trend.
Reason: gold trends in bursts, option prices assume moves are symmetric and random; the buyer's loss is capped at the premium.
Direction: gold above its close 60 trading days ago = calls, below = puts. A new 1/H position every day (no start-day luck).
F1 at-the-money option, 21 trading days. F2 at-the-money option, 63 days. F3 at-the-money bought / 1sd sold spread, 21 days. F4 same, 63 days.
Prices: Black-Scholes at GVZ plus half a point (we pay up), rate = Fed funds, $0.06 per share round trip per leg. Marked daily, held to expiry.
Controls: against the trend, always calls, always puts, and gold itself.
PRIMARY = F2 (longer options, fewer fees). Pass: profit on premium in 2008-14, 2015-22 and 2023-26, puts and calls each not losing overall, t > 2.5.
Account view: premium outstanding fixed at 10% of the account; report yearly ROI and worst drop.

## Round 2 (written before running): SELL the at-the-money spread that profits if the trend merely does not reverse
F1-F4 failed (primary F2 t 0.1). The "against trend" control lost in all three periods, so its seller won. Found by looking: treat as a lead.
Rule S: gold above its close 60 trading days ago -> sell the at-the-money put, buy the put 1 expected move lower. Below -> sell the
at-the-money call, buy the call 1 expected move higher. 21 trading days, new 1/21 position daily, held to expiry, marked daily.
Seller prices: GVZ minus 1.5 points on the option sold, minus 0.5 on the option bought, $0.10 per share total fees and slippage.
Return is on maximum possible loss. Bar: positive in all three periods, BOTH sides positive, t > 3 (many tests so far),
survives trend 20-120 days, 0.5/1.5 expected-move strikes, 42 days, and vol 3 points lower; and beats plain gold exposure (alpha t > 2).

## Round 3 (written before running)
G. Daily pattern batch on GLD closes, one-day-lagged signals, 2 bp round trip, long and short versions both counted as tests.
 Pick on 2004-2014 only (|t| > 2), then the picked direction must be positive in 2015-2022 AND 2023-2026.
H. Best ROI from owning gold: average of long-or-cash signals over 20/60/120/250 days (no picking), sized to a target swing,
 cash earns Fed funds - 0.3%, borrowing costs Fed funds + 1.5%, 2 bp costs. Compared with simply holding GLD.
