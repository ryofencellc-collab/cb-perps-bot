# Thesis exam: sized gold with a trend brake (marks set Dec 26 2026, before running)
Claim: this rule beats holding gold for the risk taken, because (a) big gold moves build over months as slow money follows, and
(b) gold's wild periods are not paid better than calm ones, so holding less then costs little.
What would be true if the claim is false: the timing is no better than the same positions placed at random dates.
| # | Test | Pass mark |
|---|---|---|
| 1 | Timing, 2005-2026: real dates vs 5,000 random date shifts of the same positions | better than 95% |
| 2 | Same test, exact daily rule, London daily prices 1971-2004 (never used) | better than 95% |
| 3 | Return per unit of risk above holding gold in both eras | both higher |
| 4 | Extra return that holding gold cannot explain, 1971-2026 joined | t above 2 |
| 5 | 1,000 random settings (trend days 10-300, swing window 10-90) | 80% beat holding per unit of risk in both eras |
| 6 | Real $10k account: whole shares, orders filled at the NEXT open, costs, interest | ROI above holding, smaller worst drop |
| 7 | Each part alone: trend only, sizing only | both parts help per unit of risk |
Verdict: proven = all 7. Supported = 1, 2, 4 and 6. Otherwise not supported.
Known weakness: the rule was picked after many failed ideas on 2005-2026, so tests 2 and the 1971-2004 half of 3-5 count most.

Change before the old half ran: the London price site refused access, so tests 2-5 use a public daily file (github.com/rundef/daily-gold-prices)
from 1975, trading from 1976. Checked against World Bank monthly prices: median gap 0.13%, 3 of 360 months off by more than 2%. Marks unchanged.
