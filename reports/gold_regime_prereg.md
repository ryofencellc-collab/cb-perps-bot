# Gold IFVG regime-switch study: pre-registration

Written 2026-12-22, before any regime-filter result was computed.

## Question
The Reddit IFVG strategy only made money in 2026. Can a switch that is known in advance (no look-ahead)
turn it on in good stretches and off in bad ones?

## Diagnostic first
Month-to-month correlation of the baseline's monthly R, 2015-2022. Near zero means past results do not
predict future results, and performance switches should fail.

## Switches (all use only information available before the session starts)
1. Performance: trade only if the last N shadow trades of the same variant (N = 10, 20, 40, 60, 100)
   have total R > 0, or win rate > 50%, or win rate > 55%. Shadow trades are computed every day even
   when the switch is off. 15 settings.
2. Volatility: 20-day realized volatility of gold, ranked against the prior 252 days. Trade only when the
   rank is above 50%, above 67%, or below 33%. 3 settings.
3. Trend strength: absolute 60-day gold return, ranked the same way. Above 50%, above 67%, below 33%.
   3 settings.

Applied to all 8,640 base variations: 21 switches x 8,640 = 181,440 combinations, plus the 8,640 with no switch.

## Selection and test
- Training 2015-2022, holdout 2023-2026-12-22, same as the first study.
- Minimum 150 training trades.
- Pick 1: highest training t-stat. Pick 2: equal-weight portfolio of the top 10 by training t-stat
  (distinct base variants). Each run once on the holdout.
- Pass bar (unchanged): holdout average R > 0.05 per trade, profit factor > 1.15, positive in 3 of 4 years.
- Report the expected best t-stat from pure noise for this many tries.
