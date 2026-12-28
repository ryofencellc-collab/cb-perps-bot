# The math exam (rules written Dec 28 2026 before running)
Question: which branches of math help, which hurt, and is there one we can use? Day one: no strategy from earlier rounds is an input.
## Part 1 Direction. About 85 methods, one textbook setting each, no tuning
Branches: time-series statistics, signal processing, probability and regimes, linear algebra, information theory and chaos, topology and risk physics, machine learning, online learning and games, portfolio optimisation, folk math (Fibonacci, moon), and digits of pi as a fake.
Exam A: 32 funds across stocks, bonds, metals, energy, farm goods, currencies (2005-2026). Exam B: every other plain fund we have that began by 2010, never used to choose anything.
Same rules for all: decide on a close, trade the NEXT close, 3 bp a side, returns over cash, longs and shorts allowed, each fund sized by its own swings, book aimed at 10% swings, at most 2x money.
PICK years 2009-2016, JUDGE years 2017-2026.
Grade is ALPHA: profit left after removing what simply holding everything (risk-balanced, long) earns, as a t-score.
LUCK LINE: every method's judge-year positions are slid by the same random number of days against the prices, 1,000 times; the best score among all methods each time gives the 95% luck line.
- WINNER: pick alpha t above 1.5, judge alpha above the luck line, positive on Exam B, positive in 2026.
- HELPS: alpha positive in pick years, judge years and Exam B, judge t above 1.
- HURTS: judge alpha t below -1, or loses money in both exams.
- NOTHING: the rest.
Team test, no peeking: the 10 best by PICK years averaged, and all methods averaged; judged on 2017-2026 and Exam B. Mark: alpha t above 2, positive 2017-19, 2020-22, 2023-26, 2026.
## Part 2 Size of swings. Forecast next-day and next-month swings for QQQ, TLT, GLD, USO, BTC with: long-run average, 20-day, exponential, GARCH, GJR, HAR, VIX (QQQ). Score: how much of the variation each explains, 2017-2026.
## Part 3 Betting math. The same edge, sized twelve ways: flat, swing-targeted, Kelly (quarter, half, full, double), martingale, reverse martingale, Fibonacci bets, stop after loss, add to losers, sit out after wins. On simulated edges the size of Two Shifts' believed edge, 20,000 years: middle result, bad year, ruin (down 50%).
## Part 4 If anything passes: add it to Two Shifts with covariance math; it must raise return per risk in 2017-21 and 2022-26 both.

## Part 1 result: 0 winners, 1 helps (turbulence), 35 nothing, 54 hurt. Team test fails. Luck line fixed at t 3.3 (first version let slid positions see future prices; slides are now 400+ days).
Several methods predict before costs and lose after them (mutual information 3.2 / 1.9, look-alike weeks 2.0 / 1.5, compression 1.6 / 3.1).
## Part 5 COST MATH (written after seeing part 1, before running). Garleanu & Pedersen: when trading costs money, move only part of the way each day.
Every signal method again, moving 10% of the way to its target each day (one setting, no search). a) How many now pass? b) Team: ten best by PICK years after costs with slow trading; also all methods weighted by the covariance of their pick-year profits (ridge, no negative weights).
The judge years have been seen once, so the bar is higher: alpha t above 2.5 on Exam A, above 1.5 on Exam B, positive in 2026 on both.
## Part 4 Math applied to Two Shifts (kept as is; this only changes SIZE). Each day's size cut by one gauge known at the prior close: turbulence, absorption, shock clusters, tail index, swing targeting, volatility premium, topology, hidden Markov on QQQ; and day size set by HAR on minute data instead of the 14-day average. Cut = off when the gauge is in the worst fifth of the past two years.
Adopt only if return per risk rises in 2017-21 AND 2022-26 and average weekly profit falls by less than 10%. 9 tries, so expect about 2 to pass by luck.

## Results so far: Part 5 fails (all teams negative in judge years). Part 2: swings are 30-46% predictable a month ahead, direction under 0.5%. Part 4: 1 of 9 passes (swing targeting, 2 expected by luck), gain tiny.
## Part 6 TRADE THE SWINGS (written before running). Forecast next-month S&P swings with HAR + VIX fitted on past years only. Premium = VIX squared minus forecast squared, against its own past 2 years.
V1: short VIXY when the premium is above its past median, long VIXY when below zero, else flat. V2: the same, scaled by premium size. Position sized to 20% yearly swings, max 1x, trade a close later, 5 bp a side, 6% borrow.
Marks: alpha over SPY t above 2.5 for 2012-2026, positive 2012-16, 2017-21, 2022-26 and 2026, worst drop under 30%.
## Part 7 AFTER A LOSS (written before running). Is Two Shifts better the day after a losing day? Next-day average after loss minus after win, 2017-21 and 2022-26, day and night parts apart. Real only if positive in both eras for the whole and t above 2.5.
Then: size 1.5x after a loss, 0.75x after a win, same average size: return per risk must rise in both eras. Control: shuffled days must show no gain.

## Final results
Part 3: no betting system adds profit. At the same average bet, on days drawn one at a time: see `scripts/math_more.py part3b`. Doubling after losses halves the account in about 1 year in 5; quarter Kelly (1.6x) is the most that keeps bad years tolerable; double Kelly ruins the account.
Part 6 FAILS: V1 -0.2% a year, V2 +2.7%, worst drops 52% and 54%, alpha t -2.3 and -2.2. The forecast premium was positive every day, so it only ever sold swings.
Part 7: Two Shifts did better after losing days, +13.5 bp (t 3.0), but +22.6 in 2017-21 and only +5.2 (t 0.8) since 2022. It meets the letter of the mark; sizing by it lifts return per risk 1.25 to 1.26 since 2022, which is nothing. Not adopted.
Swing targeting on Two Shifts meets its mark (2.01 to 2.11, 1.25 to 1.30) but costs $3 a week and about 2 of 9 were expected by luck. Not adopted; paper rules unchanged.
Overall: 90 methods, 0 winners. Closest: yearly trend with a covariance mix (Black-Litterman style, t 0.5 on Exam A, 2.9 on Exam B).
