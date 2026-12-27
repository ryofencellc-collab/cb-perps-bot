# Strictly math: sizes, not signals (written Dec 26 2026 before running)
No new patterns. Three frozen parts: D day shift, N night shift, S snapback.
Step 1 LUCK SHRINK. Take the t-scores of all daily ideas tested tonight (winners and losers). Fit t ~ Normal(mu, 1 + tau^2) by maximum likelihood.
 A part's believed edge = its tested edge x [(t tau^2 + mu) / (1 + tau^2)] / t. Then use the LOWEST of that and any harsher evidence:
 D: its average since publication (May 2024). S: the average over all 35 stocks tested, not the 13 winners.
Step 2 BEST SIZES. Multipliers a, b, c on the base sizes (D 2%/max 2x, N max 1x, S max 1x). Limits: day at most 4x, everything held overnight at most 2x, borrowing at Fed funds + 1.5%.
 20,000 simulated years (10-day blocks of real joint days since 2023, averages reset to the believed edges). Pick the sizes with the highest middle outcome among those with at most a 5% chance of a 25% drop in a year.
Step 3 CHECK. Each January 2020-2026 repeat steps 1-2's shrink-and-size using only earlier days (S only from 2025, when it had two years), and compare with the fixed base sizes. The formula is worth using if its return per risk is not lower than the base sizes'.
Also: how much could be taken out every week, and what account size $100 a day needs.

## Added after steps 1-2, before step 3 finished
Step 2b DOUBT. Steps 1-2 treat the believed edges as known. Here every simulated year first draws each part's true edge from its own uncertainty (tested error x tau/sqrt(1+tau^2); doubled for S, which has only three good years). Same limits. This version is the final answer.
