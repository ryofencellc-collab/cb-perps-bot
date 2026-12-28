# Flow math: cause, size, time, cost (written Dec 28 2026 before the data arrived)
Method borrowed from Pan (2026): measure signed flow, regress FUTURE returns on it at many horizons, check the reaction over time, run a backward placebo. Then add what the thesis did not: trade only when the expected move is larger than the cost.
## F1 Crypto order flow (first time flow is used here; prices alone were tested before)
Data: Binance public archive, one-minute bars with buyer-started volume, Jan 2021 to Dec 2026: perps BTC ETH SOL XRP DOGE, spot BTC ETH. Flow = (buyer-started minus seller-started dollars) / the past day's average minute volume.
A MEASURE. Move per 1 normal burst (sd) of flow, in bp, over the next 1, 5, 15, 60, 240 minutes, by year, for own flow and BTC flow, with the coin's own last return held fixed. Placebo: the same against the PAST return.
B TRADE. One ridge regression per coin and horizon (15, 60, 240 minutes). Inputs: own perp flow, BTC perp flow, ETH perp flow, BTC spot flow, and own and BTC returns, each summed over 1, 5, 15, 60, 240 minutes and divided by normal size. Fit on the past 12 months, refit every month, never sees the month it trades. Entry one minute after the signal.
 Trade long or short when |expected move| is above k x round-trip cost, k = 1, 1.5, 2; hold the horizon; one trade at a time per coin. Cost 4 bp a side (Coinbase 2 bp taker, about 1 bp exchange fee, 1 bp slippage).
 9 versions, picked on 2022-2024 (five coins together), judged ONCE on 2025 and 2026: both positive after cost, t above 3 by day, at least 100 trades a year, positive in 3 of 5 coins. Control: the same with the flow inputs removed.
## F2 Cross-market math for the Nasdaq
Every 5 minutes 10:00 to 15:30: predict QQQ's next 15, 30, 60 minutes from the last 5, 15, 30, 60, 240 minutes of the Nasdaq, S&P, Treasuries (TLT), gold, silver, oil, Germany, Japan, small caps and Bitcoin, plus the move since the open. Same ridge, past 24 months, refit monthly, enter one minute later, trade when |expected| is above k x cost (0.5 bp a side), k = 1, 2, 4.
 9 versions picked on 2019-2023, judged on 2024, 2025, 2026: all positive after cost, t above 2.5, link with Two Shifts below 0.3.

## Results: F1 FAILS, F2 FAILS (details at the end)
## F3 SLOW FLOW (written before running). Costs matter less over days.
For each coin: net signed flow over the past 1, 3 or 7 days minus what the price move over the same days explains (past-180-day regression). Positive leftover = buyers were absorbed. Bet with it or against it (sign learned on the pick years), hold 1, 3 or 7 days in overlapping slices, five coins, each sized to 20% yearly swings, max 1x in all, 4 bp a side.
9 versions picked on Jul 2021-2023, judged on 2024, 2025, 2026: all positive after cost, t above 2.5.

## Details
F1 A: a normal burst of buying moves the coin 4 to 8 bp in the SAME minute in 2025-26. Over the next 1 to 60 minutes it adds between -1.5 and +0.8 bp (at most +0.06 in the next minute), not different from zero except a few tiny amounts. It does not come back either: impact is instant and stays. Own flow and Bitcoin flow behave alike.
F1 B: every version lost on 2022-24 (best t -0.0). In 2025-26 the picked model found 3 trades worth more than their cost. At half the cost: 2025 zero, 2026 -10.8 bp a trade. Flow inputs did not beat prices alone.
F2: forecasts link 0.01 to 0.03 with outcomes. Picked version 2024 +1.0%, 2025 +2.7%, 2026 -5.1%, t -0.2.
Reading: the price finishes reacting inside the minute, so minute data shows the effect but cannot trade it. The S&P option-flow version remains untested for lack of data; this makes it less likely to pay.
F3 FAILS: picked 7-day flow held 1 day; 2024 -67%, 2025 +17%, 2026 -22%, 2024-26 t -1.7.
