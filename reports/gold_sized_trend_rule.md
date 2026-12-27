# Frozen rule: sized gold with a trend brake (Dec 26 2026)
After each close: count how many of these are true: GLD above its close 20, 60, 120, 250 trading days ago. Share = count / 4.
Swing = 30-day exponentially weighted volatility, yearly. Position = share x min(2, 25% / swing) of the account in GLD, rest in T-bills/cash fund.
Two-sided version: 60/120/250 days, 2 x share - 1 (negative = short).
| 2005-2026 | ROI a year | worst drop | 2026 |
|---|---|---|---|
| Hold GLD | 9.8% | -46% | -16% |
| Rule, up to 2x | 12.7% | -43% | 0% |
| Rule, no borrowing (swing cap 1x, the version being paper traded) | 8.3% | -28% | -1% |
| Two-sided, up to 2x | 11.0% | -42% | +13% |
Untouched 1975-2004 exam (monthly prices, one extra month delay): rule 7.3%, hold 3.0%, cash 6.9%.
Losing or flat 2012-2018. 25% is a risk dial shown among 10/15/20/25/30%, not a discovery. Weekly rebalancing 13.1%, one day late 12.1%, 5x costs 11.6%.

Correction Dec 26: the no-borrowing row first showed 9.1% / -35%, from a slightly different cap. The paper run uses the version above.
