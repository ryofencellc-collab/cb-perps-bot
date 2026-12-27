# Forced flows (marks set Dec 26 2026 before running)
R1 Pension rebalancing (Harvey, Mazzoleni, Melone 2025). Calendar signal: a 60/40 SPY/IEF mix reset at each month end; how far stocks are above 60% on the current day, used only in the last 5 trading days of the month.
 Stocks overweight -> short SPY, long IEF next day; underweight -> the reverse. Threshold version: average drift of 60/40 mixes reset whenever they stray 0 to 2.5%. Position = signal / its past-year swing, max 1x a leg.
 R1b long side only (buy SPY when stocks are underweight). 1 bp a side.
R2 Single-stock leveraged funds at the close: TSLA NVDA AMD AAPL AMZN MSFT NFLX, real minute prices. If the stock has moved 3%+ from yesterday's close by 15:30, ride it to 16:00 (long or short), 1x split over signals, max 1x. 2 bp a side.
 The funds grew after mid-2022, so the claim is 2023-2026 only; 2017-2021 is the control and should be about zero. R2b same from 15:00.
R3 The next morning: fade the last half hour of R2 days from the close to 09:31 (forced flow should reverse).
Marks: positive in 2023-2025 and 2026, t above 3 in the claimed period for R2/R3, R1 also positive before 2023; link with Two Shifts below 0.3.

## ODD-LOT TENDERS (written before any filing was read)
All SC TO-I filings since 2018 that mention odd lots (US-listed common stock, cash, fixed price or Dutch auction). For each: price range, dates, final purchase price from the closing amendment.
Rule: on the 5th trading day before the first stated expiration, buy 99 shares at the close only if the price is at least 1% BELOW the minimum offer price. Tender at the minimum. Receive the final price.
If the offer is withdrawn, sell at the close 5 trading days after. Fees $0 to trade, $20 a tender assumed. Missing price data is counted and reported, not hidden.
Marks: at least 20 trades; 85%+ winners; average gain above $30 after the fee; worst loss under $300. Reported: trades and dollars a year, money tied up.

## SNAPBACK on untouched stocks (written before the data arrived)
R3 on 7 stocks: primary spec (15:30, 3%) t 1.5 since 2023, so it FAILED its t mark; but all six specs were positive since 2023 and negative in the 2017-22 control. Fresh test:
Heavy leveraged-fund names, never used: MSTR COIN PLTR SMCI GOOGL MU AVGO HOOD INTC BABA (those available). Control names with little leveraged-fund money: JNJ PG KO PEP MCD UPS (those available).
Rule, fixed: stock moved 5%+ from the prior close by 15:00 -> at the close take the opposite side of its 15:00-16:00 move, out at 09:31. Also 3%+. 2 bp a side, stress 6 bp. Equal split, max 1x.
Marks: heavy names 2023-2026 average trade above +15 bp after cost with t above 2.5, positive in 2024, 2025 and 2026, and clearly better than the control names.

## SNAPBACK passed on fresh stocks. Next (written before running): fit with Two Shifts
All 13 heavy names together, rule 15:00 / 5%, 2 bp a side, equal split over the day's signals, max 1x and at most 25% of the account in one stock.
THREE SHIFTS v2 = Two Shifts (frozen) + snapback at half size; borrowing at Fed funds + 1.5% above 1x overnight long. Judged on 2023-2026 only, because the leveraged funds were small before.
Marks: snapback link with Two Shifts below 0.3; adding it raises return per unit of risk in 2024, 2025 and 2026 separately; worst drop not above 20%.
Checks: 5-minute-late entry is impossible at the close, so test entry at 15:55 instead of 16:00; exits 09:31 / 09:45 / 10:00; nights with excluded jumps over 35% counted; earnings-size gaps reported.

## Glitch test (written before running)
Signal from 15:00 to 15:50 only. Entry = official closing price, exit = official next open (Yahoo), fully separate from the signal's price source. Also exit at 09:31 minute price. Must keep at least half of the edge with t above 2.5 since 2023.

## Result of the glitch test: +23 bp, t 2.4 (mark 2.5): narrow FAIL at a 15:50 signal; +44 bp, t 4.4 when the signal runs to 16:00. The "funds push it" story is only partly supported:
the snapback also happens when the late move goes against the day. REAL-WORLD VERSION (written before running): decide on the 15:57 price, fill at the 15:59 price, out at 09:31, 3 bp a side.
Marks: all 13 names since 2023: above +15 bp, t above 2.5, positive 2024, 2025, 2026; fresh names alone positive in total. If passed: paper trade at half size next to Two Shifts, signals from the live feed.
