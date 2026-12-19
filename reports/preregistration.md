# Pre-registration (written BEFORE looking at the holdout year)

Committed: 2026-12-19. Research period: 2017-07 → 2025-12-19. Holdout: 2025-12-19 → 2026-12-19 (never used for selection).

248 configurations were tried on the research period (reports/lab_trials.csv). Effective
number of independent trials from the return-correlation eigenvalues: about 2–4 per universe.

## Finalists (fixed rules, no parameters fitted on the holdout)

| ID | Rule | Research Sharpe | CAGR | Max DD | 3x costs Sharpe |
|---|---|---|---|---|---|
| **C5 (primary)** | Blend of C1+C2+C3 signals, 25% vol target, BTC+ETH | 1.31 | 27% | 21% | 1.01 |
| C1 | Trend ensemble (7–180d), short side at 30%, ETH only trades with BTC's trend | 1.35 | 30% | 24% | 1.06 |
| C3 | EWMAC 5 speeds, same overlays as C1 | 1.28 | 24% | 23% | 1.05 |

## Decision rule for the holdout (fixed now)

Primary C5 goes to paper trading if on the holdout year:
- it does not lose more than 15%, and
- its max drawdown stays under 30%, and
- it beats or matches the vol-targeted buy-and-hold baseline on max drawdown.

A losing year alone is not disqualifying (a trend strategy can have flat or down years, e.g. 2022 was −2%),
but a result outside those bounds sends us back to research. C1/C3 are reported for information only
and cannot replace C5 based on holdout results.
