# January fund trade (frozen Dec 27 2026, before the buying day)
Rank US closed-end funds ($0.3m+ traded a day) by this year's total return on the close before the buying day. Buy the 20 worst, equal money, at the close of the 4th-last trading day of December (Dec 28 2026). Sell at the close of the 15th trading day of January (Jan 25 2027).
Hedged version: also short SPY 51%, IEF 39%, HYG 76% of the money in the funds. List in `paper/january/list.csv`, hedge in `paper/january/hedge.csv`.
Tested on 18 Januaries (2008-09 to 2025-26), 0.15% a side, on $10,000:
| | Funds only | With hedge |
|---|---|---|
| Average | +$336 | +$267 |
| Losing years | 3 of 18 | 4 of 18 |
| Worst year | -$1,330 | -$710 |
| Since 2016, average | +$367 | +$216 |
Same trade in other months: about zero (hedged -0.65%). 90 of 90 nudged versions positive on average, also since 2017.
Why it should work: small investors sell losing funds in December for tax reasons and buy back in January (Starks, Yong, Zheng 2006; Carrion and Zhang 2024 found it stronger lately).
Doubts: winners bounced almost as much as losers, so tax selling is not the full story. About 80 funds that no longer trade are missing from the data. 18 Januaries is a small sample. Eight ideas were tried this round.
Plan on about $200 (hedged average x 0.76 for luck). One January cannot prove or kill it: a loss is expected about 1 year in 5.
