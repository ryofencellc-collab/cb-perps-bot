# cb-perps-bot

Systematic trend-following bot for **Coinbase US perp-style futures** (nano BTC `BIP`, nano ETH `ETP`),
offered by Coinbase Financial Markets, a CFTC-registered FCM. Picked because it is open to a US
green card holder with a NY address and gets 60/40 futures tax treatment.

**Status: strategy C5 is paper trading hourly on GitHub Actions. No real money until 30+ days of paper trading.**

## The strategy (C5)

Once a day (00:00 UTC) it blends three trend signals per coin into a position from −1 to +1:

1. **Trend ensemble**: the average direction of the 7, 14, 30, 60, 90 and 180-day returns
2. **Moving-average ensemble**: how many of the 10/20/50/100/200-day averages price is above (long only)
3. **EWMAC**: exponential moving-average crossovers at 5 speeds (the managed-futures standard)

Rules on top: shorts are held at 30% size (crypto drifts up over time), ETH only trades in the
direction of BTC's trend, and position size targets 25% annual volatility, capped at 3x leverage.
No parameters are fitted: every number above was fixed in advance.

## Results

All results are net of 0.10% fees + 0.03% slippage per fill and 10%/yr funding always charged against
us, with whole contracts only and a $1,000 account split across BTC and ETH.

**Research period, Jul 2017 → Dec 2025 (8.5 years)**

| | C5 | Buy & hold (same risk sizing) |
|---|---|---|
| Annual return | 27% | 32% |
| Sharpe | 1.31 | 0.83 |
| Worst drop | 21% | 67% |
| Sharpe at 3x fees | 1.01 | |

Year by year (C5): 2017 +39% (half year), 2018 +11%, 2019 +20%, 2020 +82%, 2021 +45%,
2022 −2%, 2023 +24%, 2024 +25%, 2025 0%.

**Holdout year, Dec 2025 → Dec 2026 (never used for any decision; BTC −47%, ETH −48%)**

| | Return | Worst drop |
|---|---|---|
| **C5** | **−4.3%** | 12% |
| Buy & hold (same risk sizing) | −30% | 43% |

The finalists and the pass/fail rule were committed to `reports/preregistration.md` before the
holdout was run. C5 met the rule.

**Account size** (whole contracts make small accounts coarse):

| Start | Research CAGR | Holdout return |
|---|---|---|
| $500 | 24% | −4.5% |
| $1,000 | 27% | −4.3% |
| $2,500 | 30% | +2.5% |
| $5,000 | 29% | +6.0% |

**Risk settings** (same signals, different position size; all three paper trade side by side):

| Profile | Vol target | Research CAGR | Worst drop | Worst year | Holdout | Paper folder |
|---|---|---|---|---|---|---|
| normal | 25% | 27% | 21% | −2% | −4.3% | `paper/` |
| aggressive | 40% | 40% | 28% | −9% | +5.6% | `paper/aggressive/` |
| max | 60% | 56% | 33% | −14% | +2.5% | `paper/max/` |

The aggressive and max settings were checked after the holdout was seen, so their holdout numbers are informational, not a clean test.

## How it was tested

- 10 years of hourly Coinbase candles for BTC/ETH (+ SOL, XRP), refreshed daily by `.github/workflows/data.yml`
- 248 configurations across 6 strategy families and 6 overlays (`reports/lab_trials.csv`)
- Robustness: nearby settings, rebalance hour, short size, 3x costs, each coin alone (`reports/lab_robust.csv`)
- Deflated Sharpe ratio to account for trying many variants
- Last 12 months held out and evaluated once
- The production code (`bot/c5.py`) reproduces the research signal exactly, and an hour-by-hour
  replay of the paper trader matches the backtest

What did **not** work after costs: 1-week momentum alone (fragile, cost-sensitive), Donchian breakouts,
RSI mean reversion, and adding SOL/XRP (shorter history, weaker results).

## Scaling to 10 coins ($1,000 each, `scripts/universe_lab.py`)

C5's rules, unchanged, were applied to 10 more Coinbase US perp markets they were never designed on.
All 12 coins had positive research Sharpe (0.50 to 1.29). Coins picked by market cap, not results.

Same window for everything (Apr 2022 → Dec 2025, a hard period):

| Setup | Capital | Per year | Sharpe | Worst drop | Sharpe at 3x fees |
|---|---|---|---|---|---|
| C5, BTC + ETH | $2,000 | 9% | 0.65 | 18% | 0.07 |
| **C5, 10 coins** | **$10,000** | **10%** | **0.96** | **11%** | **0.58** |
| C5 at 40% vol, 10 coins | $10,000 | 14% | 0.85 | 20% | 0.48 |
| Full-size shorts, 10 coins | $10,000 | 8% | 0.56 | 22% | −0.02 |

10 coins: BTC, ETH, XRP, SOL, DOGE, LINK, XLM, BCH, AVAX, LTC. Paper accounts `paper/ten/` and `paper/ten40/`.

## "Go wild": the growth frontier (`scripts/frontier.py`)

Target was $100/day on $10k (~365%/yr). Tested 8 strategy families x 5 leverage settings with intrabar
liquidation (5% maintenance). Cross-coin momentum, 24h breakouts and 1-day reversal all lost money even
unleveraged. Only C5 scales; growth peaks around 100% vol / 5x and collapses beyond (liquidations).

| C5 at 100% vol, max 5x | Per year | Worst drop | Liquidated |
|---|---|---|---|
| BTC + ETH, Jul 2017 → Dec 2025 | 80% | 45% | no |
| 10 coins, Apr 2022 → Dec 2025 | 25% | 34% | no |
| 10 coins, holdout 2026 | +11% | 16% | no |

Paper account `paper/wild/`. Nothing tested reaches $100/day from $10k without compounding or added capital.

## The $100/day search, final answer (`scripts/one_year_odds.py`)

Also tested and rejected: SPY/QQQ (best 13%/yr), 0DTE options on SPY/QQQ/IWM ($210k across 21 accounts → $58k),
SVXY volatility selling, sector rotation, managed-futures trend (Sharpe 0.49), multi-strategy blends (worse than crypto alone).

One year from $10,000, 10,000 simulated paths, liquidation-aware:

| C5 risk setting | History | Chance of averaging $100+/day | Chance of losing >25% | Chance of losing >50% |
|---|---|---|---|---|
| 100% vol, 5x | 2017–2025 (bull-heavy) | 7% | 7% | 0.4% |
| 150% vol, 10x | 2017–2025 (bull-heavy) | 21% | 12% | 4% |
| 100% vol, 5x | 2022–2025 (hard market) | 1% | 13% | 0.6% |
| 150% vol, 10x | 2022–2025 (hard market) | 6% | 20% | 5% |

## Meme coins

**Established memes (backtest, `scripts/meme_lab.py`).** 13 Coinbase-listed memes, long only (no US meme perps),
DEX-level costs (0.3% fee + 0.2% slippage per swap). Equal-weight portfolio:

| | Research Sharpe | Research worst drop | Last 12 months |
|---|---|---|---|
| Hold | 0.35 | 56% | −38% |
| Fast EWMAC trend (best) | 0.83 | 20% | −8.5% |

Trend rules beat holding, but are weaker than C5 and fail the gate (Sharpe < 1). Adding a 20% meme sleeve to C5
since 2021 nudged Sharpe from 0.76 to 0.84 (correlation 0.36). Not worth the self-custody wallet, DEX execution
and tax complexity at $1,000. Survivorship bias flatters these numbers: dead memes never got listed.

**New Solana memes (forward paper trading, `bot/meme/scanner.py`, state on the `meme-data` branch).**
Every ~10 min: trending Solana pools from GeckoTerminal → safety filters ($100k+ liquidity, 1–120 days old,
RugCheck score ≤ 30, no danger flags) → three $100 paper accounts (momentum, dip-buy, and a random-pick control) →
every fill and mark priced with a real Jupiter quote for the actual $20 size, plus 1% latency haircut and $0.10
network fee. Exits: +40% / −20% / 24h. Rejected coins are tracked for 24h to measure what the filters avoided.
Judge it with the top-3-trades-removed check: one published 15-day memecoin paper bot went from +118% to −51% without its 3 best trades.

## Pipeline

| Workflow | When | What |
|---|---|---|
| `data.yml` | daily | refresh price history in `data/` |
| `paper.yml` | hourly | one C5 paper cycle, state in `paper/` |
| `research.yml` | manual | rerun the lab sweep (never changes the approved strategy) |
| `meme.yml` | every 10 min | one meme paper scan, state on `meme-data` branch |
| `tests.yml` | every push | engine, sizing parity, no-lookahead tests |

## Safety rails

- Max 3x leverage, 25% vol target, whole contracts
- Daily loss halt −10%, total drawdown halt −50% from peak
- Live trading refuses to start unless `reports/approved.json` approves C5 and paper trading shows 30+ days within the 30% drawdown limit
- API key: **trade** permission only, never withdraw

## Taxes

US regulated futures: Section 1256, 60% long-term / 40% short-term, Form 6781. As a green card holder
you're a US tax resident on worldwide income; if you're also a Trinidad tax resident, check treaty and
foreign-tax-credit handling with a tax pro who knows both.

## Before going live

- [ ] 30+ days of paper trading (`paper/log.csv`)
- [ ] Coinbase derivatives approved, real fee per contract confirmed, `FEE_PER_SIDE` updated
- [ ] `python -m bot.live --check` shows the right product IDs
- [ ] 1-contract manual open/close test
- [ ] Deploy hourly runner to Railway with `LIVE_TRADING=yes` and secrets

## Local

```
pip install -r requirements-dev.txt
pytest -q
python scripts/lab_run.py          # full sweep (research period only)
python scripts/lab_robust.py       # robustness on the shortlist
python -m bot.trader               # one paper cycle
```

## Gold IFVG study (Reddit "first 15-minute IFVG after 6pm" strategy), Dec 2026

Data: Dukascopy spot gold, 1-minute candles, 2015 to 2026-12-22 (4.24M minutes, `gold-data` branch,
pulled by `.github/workflows/gold-data.yml`). Engine: `bot/gold.py` (tests in `tests/test_gold.py`).
Costs on an MGC basis: 0.1 entry slippage + 0.15 commission, +0.2 on stop exits. Plan written first:
`reports/gold_prereg.md`.

**Replica check.** The coded rules reproduce his December: losses Dec 14, 15, 16 (his $6.4k drawdown),
then wins Dec 17, 20, 21 (his posted short).

**His exact rules, 3,009 trades over 12 years:** 51% wins, -0.20R per trade after costs, +0.025R before
costs. Negative in 11 of 12 years. 2026 is the only positive year (+0.12R, 58% wins); Oct-Dec 2026 was
57 trades at 65% wins, the stretch he has been posting.

**8,640 variations** (session, timeframe, stop type, target, breakeven, window, trend filter, minimum stop
size): 2% were positive on 2015-2022; best t-stat 1.18, which is noise for this many tries. Helpful
parts: bigger minimum stop, wick stop, no breakeven. Session and target size barely matter.

**Frankenstein** (best part in every category, picked on 2015-2022): -0.03R per trade on 2023-2026,
fails the pre-registered bar. The best single training variant: -0.08R on holdout. Not tradeable.

**TopStep 50K, his rules, starting on every day:** at $500 risk per trade, 8.5% pass when starting in
2015-2025, 50% when starting in 2026. The strategy works in this year's gold market, not in general.

### Regime switches (pre-registered in `reports/gold_regime_prereg.md`)
Past results barely predict future ones (month-to-month correlation 0.05 on 2015-2022). 21 switches
(recent performance, volatility rank, trend-strength rank) x 8,640 variants = 185,064 combinations.
Only "trade when gold's 60-day move is unusually large" helped most variants, and only by ~0.02R.
Best training combination: t = 3.1, below the ~4.7 that luck alone produces over 59k tries.
Holdout 2023-2026: top pick -0.04R per trade; top-10 portfolio -0.02R. Both fail.

Closest thing to an edge (exploratory, not a pre-registered pick): his exact rules, but skip any trade
whose stop is under 0.2% of price. +0.056R per trade on 2015-2022 (302 trades) and +0.053R on 2023-2026
(334 trades, 3 of 4 years positive, profit factor 1.11). Consistent but tiny: about 2.5R a year.

## Prop-firm math: zero edge, TopStep 50K (`scripts/prop_math.py`)
Model: one coin-flip trade a day (win chance = 1/(1+RR), so zero edge), costs 5% of risk, TopStep 50K
combine and Express Funded rules as published Dec 2026, trader keeps 90% of payouts.
- Best of 680 sizing plans: risk $600 a day at 2:1 in both stages. Passes 27%, ever paid 8.6%,
  fees ~$90 per attempt, payouts ~$220 per attempt: **about +$120 per attempt with no edge**.
- Lumpy: 10 attempts break even half the time; 50 attempts profit 81% of the time (median +$4.6k);
  100 attempts 92% (median +$10.7k).
- Still positive at 10% costs, or with a 1-point-lower win rate; negative at 15% costs.
- Risks not in the model: Topstep can act on "excessive purchases" of combines and on gambling-style
  sizing ($600 is 30% of the max loss), and it changed payout caps in 2026.

## Variable screen, "straight math" (`scripts/feature_screen.py`, plan in `reports/feature_prereg.md`)
1,328 tests of simple variables (time of day, day of week, past returns, volatility, range position,
moving-average distance, volume, BTC lead, VIX term structure) on 11 coins, gold and SPY.
- 171 passed a 5% false-discovery test on 2015-2022; 146 kept the same sign on 2023-2026. The
  patterns are real (mostly short-term snapback, plus gold's time of day).
- Every strategy built from them loses after costs. Crypto signals are ~7x too small for Coinbase fees
  (`reports/feature_breakeven.csv`).
- Strongest single pattern: gold falls in the last hour before the 5pm ET close (t = -9.5 on training,
  still negative on holdout) and rises at 7pm ET. Worth ~1-2 basis points per hour. Holdout before costs:
  +5.2%/yr, Sharpe 1.25. After full-size GC costs: +0.3%/yr. After micro (MGC) costs: -3.6%/yr.
- SPY overnight/next-day signals clear costs but net Sharpe is only ~0.2-0.25.
Conclusion: the math finds real effects, but each is smaller than the cost of trading it.

### Prop firms ranked, zero edge (`scripts/prop_rank.py`, `reports/prop_rank.csv`)
Same coin-flip model, each firm's 50K rules and list prices (Dec 2026; assumptions noted in the script).
Best plan was $600 risk at 2:1 for every firm. Expected value per attempt, list price:
Topstep consistency +$120, Topstep standard +$119, MyFundedFutures Rapid EOD +$51, LucidFlex +$48,
Take Profit Trader +$6. Only Topstep stays positive if costs double. Topstep wins on price ($49/month,
and most attempts end inside a month). Apex and Tradeify not modeled: 2026 rule overhauls left
prices/caps unclear.

### Fixed-hour bracket entries on gold (`scripts/gold_tilt.py`, `scripts/gold_6pm.py`)
276 rules (entry hour x direction x stop size x target), one trade a day, picked on 2015-2022.
Top pick: buy at the 6pm ET reopen, stop = 1x 14-day average daily range, 1R or 2R target, out by 4:55pm.
+0.04R per trade over 12 years, positive 8 of 12 years, max drawdown ~17R. But 76-88% of trades end on the
time exit, and a plain hold from 6pm to 4:55pm gives nearly the same numbers year by year: it is gold's
own up-trend (gold roughly tripled 2015-2026), not a timing edge. Down years for gold are down years for it.

## Trend everywhere: C5's frozen rules on new markets (`scripts/trend_everywhere.py`)
C5's rules, unchanged, on 14 ETFs (2005+), spot gold (2015+) and 10 coins. Sleeves equal-risk,
portfolio at 15% target vol, costs included. Non-crypto markets are fully out of sample for these rules.
- Works best on crypto (sleeve Sharpe 1.4, partly in-sample) and gold (0.73, but gold buy-and-hold was 0.64).
- Weak on stocks, sectors and bonds (Sharpe 0.1-0.4, below buy-and-hold for stocks).
- Sleeves barely move together (correlations -0.1 to 0.2, except stocks vs sectors), so the mix helps:
  portfolio Sharpe 0.90 (2008-2026), 1.17 (2015-2026), 0.98 (2023-2026); ~13-17%/yr at 15% vol;
  worst drawdown 24%; down years 2008, 2011, 2012, 2015 (-20%), 2022.
- Scale: ~15%/yr means ~$1,500/yr on $10k. Not $100/day without far more capital or dangerous leverage.

## Million-strategy search (`scripts/million.py`, `scripts/million_judge.py`, plan in `reports/million_prereg.md`)
1,083,600 strategies: 42 base signals, alone or two that must agree, flipped or not, held 1-10 days,
long/short/both, on 25 markets, costs included. One strategy checked by hand (exact match).
- 838 passed a 5% false-discovery correction on 2015-2022 (or earlier): 765 of them on BTC/ETH.
- 341 also had holdout Sharpe > 0.5 and beat buy-and-hold on 2023-2026: 336 on BTC/ETH, 5 on sector ETFs.
- Nearly all are the same idea: be long BTC/ETH when price is above its averages or rising over 3-120 days
  (including "RSI(14) above 70 = buy"). That is crypto trend following, which C5 already trades.
- Decay: survivors' Sharpe 1.65 in training -> 0.46 on holdout; naive top 1,000 by training -> 0.36.

### Meta-labeling the gold IFVG (`scripts/gold_metalabel.py`)
Scored every setup with 15 variables known at entry (direction, time, day, stop size vs price and vs
daily range, recent moves with/against the trade, distance from the 20-day average, volatility and trend
ranks, with-trend flag; plus session for the pooled set). Logistic regression and gradient boosting trained
on 2015-2022; take the top 40% of scores. Holdout AUC 0.49-0.52 (coin flip). The boosting filter looked
great in training (+0.25R per trade) and lost on 2023-2026 (-0.05 to -0.06R): textbook overfitting.

### Gold time-of-day with cheap execution (`scripts/gold_hours_exec.py`)
Short 16:00-16:59 ET + long 19:00-19:59 ET (hours picked on 2015-2022), one full-size GC on TopStep fees
($4.32 round trip), with realistic fills. Market orders: -$1,719/yr per GC on 2015-2022, +$5,918/yr on
2023-2026, carried by 2026 alone (+$30,920; 2024 was -$18,222). Limit orders that must be traded through:
-$287/yr and +$2,769/yr, also 2026-driven. Once you enter at a price you can actually get, the hourly
pattern mostly disappears: part of it happens in the first minute, before an order can fill.

## Ride the money printer: strategy rotation (`scripts/rotation.py`)
~30k active strategies per market (million-search grammar), 10 coins + 15 ETFs, stocks back to 1993.
- Winners barely keep winning: rank correlation year-to-next-year 0.03 (crypto), 0.10 (stocks).
- Trade last year's top 10 next year: crypto -14.9%/yr on average (random strategies -2.6%): crypto winners
  tend to reverse. Stocks +1.2%/yr (random -0.3%), beat random in 59% of market-years; buy-and-hold +9.8%.
- Ride the best until its last 3 months turn negative: crypto +2.4%/yr (Sharpe -0.04), stocks +1.3%/yr
  (Sharpe 0.12), vs buy-and-hold 41% / 9%. Median ride: 3 months.
- What each year's top 100 share (hindsight): the year's market direction. Long-only in up years, short in
  down years (2000-02, 2008, 2022; crypto 2018, 2022, 2026). Picking the winner in advance = calling the
  market's direction, which slow multi-market trend following does more robustly.

## Dissecting market direction (`scripts/direction.py`, `scripts/direction_top5.py`)
41 variables for SPY (trend, volatility, VIX and its term structure, sector breadth, risk-appetite ratios,
bonds, T-bill rate, gold, bitcoin, month, election cycle) and 31 for BTC (trend, alt breadth, ETH/BTC,
stocks, VIX, gold, bonds, rates, halving cycle, month, weekday), predicting the next week / month / 3 months.
Train 1994-2012 (crypto 2017-2022), holdout 2013-2026 (2023-2026).
- 256 tests, 0 survive a 5% false-discovery correction.
- Strongest consistent links: SPY next week after a sharp drop (low RSI(2), down 5 days) or with VIX high vs its
  past year tends to be up (buy-the-dip / fear effect), small: rank correlations -0.04 to -0.10 and +0.08 to +0.11.
- Trend variables (200-day average, momentum) do not predict SPY's next 1-3 months. Their value in trend
  following comes from sitting out crashes, not forecasting returns.
- Timing with the top 5 training variables lost to buy-and-hold and to the 200-day rule in every case on holdout.

### Non-price data vs direction (`scripts/fetch_macro.py`, `scripts/direction_macro.py`)
Fetched via GitHub Actions: 19 FRED series (yield curve, Baa/Aaa credit spreads, NFCI/ANFCI, St. Louis stress,
jobless claims, real-time Sahm rule, unemployment, fed funds, 10y yield, real yield, inflation expectations,
dollar, Fed balance sheet, M2, consumer sentiment), Shiller CAPE (extended past Sep 2023 with price), Deribit
BTC funding rates (2019+), crypto Fear & Greed (2018+). Each shifted by its publication lag.
- 155 tests (SPY 1/3/12 months, BTC 1/3 months): 1 survives (BTC next month higher when jobless claims are
  well above their 1-year low; holdout same sign), but as a timing rule it sat in cash all of 2023-2026.
- Consistent but weak: expensive stocks (high CAPE) and high inflation expectations -> lower returns;
  high BTC funding (crowded longs) -> lower next-month BTC returns. None strong enough alone.
- A macro timing signal for SPY beat buy-and-hold in 1994-2012 (Sharpe 0.92 vs 0.47, it dodged 2000-02 and
  2008) and lagged it in 2013-2026, exactly like the 200-day rule. It adds nothing beyond the 200-day rule.

### Fakeout test (`scripts/gold_fakeout.py`)
Is the first IFVG of the session a stop-hunt fake and the next one real? Gold sessions have 4.25 setups on
average (94% have 2+); the first trade stops out 49% of the time. Policies: first only, second only, second
chance after a stop-out, up to 2/3/all per day, and fading the first trade after it stops out.
- His exact rules: every policy loses every year 2015-2024; more trades per day = bigger losses
  (first -0.20R/day, all setups -0.40R/day). Fading the failed first trade: -0.11R/day.
- Skipping stops under 0.2% of price: all policies near flat on 2015-2022 (-0.02 to -0.05R/day) and positive
  on 2023-2026 (gold's rally). Second-only did worse than first-only on 2023-2026. No sign the first setup
  is a fake or that the move after a stop-out is more reliable.

### Gates (`scripts/gold_gates.py`) -> first lead that survives the correction
13,642 two- and three-condition gates on 14,878 gold IFVG setups (both directions required). 19 survived a 5%
false-discovery correction on 2015-2022; as a group they averaged ~0 on 2023-2026, but one family held:
evening entries + stop >= 0.19% of price + stop >= 0.15x the 14-day range. 759 trades 2015-2026, 59% wins,
+0.134R per trade after costs, 11 of 12 years positive, max drawdown 11.5R, longs and shorts equal.
Nudging every threshold: 65% of nearby settings positive in both periods; nearly all with the stop >= 0.19%
condition. Frozen for a forward test in reports/gold_gate_frozen.md.

### Out-of-market test: frozen gold gates on BTC/ETH (`scripts/crypto_gates.py`)
Coinbase 5-minute candles 2017-2026, same IFVG rules and ET sessions, gates transferred as crypto-training
top-third cutoffs, nothing re-optimized, Coinbase perp costs (0.13%/side).
- Gates cut losses a lot versus all setups (BTC A: -0.80R -> -0.24R per trade) but every gated set loses
  after costs, 0-2 positive years of 10.
- Before costs: BTC A -0.02R, BTC B +0.02R, ETH A +0.06R, ETH B -0.00R: about zero. Fees cost 0.11-0.22R
  per trade because crypto stops are 1-2.5% and fees 0.26% round trip.
- The gold families do not transfer to crypto. Either they are specific to gold's sessions and futures
  market, or part of their gold result is luck; the forward test decides.

### Walk-forward gate selection on gold (`scripts/gold_gates_wf.py`)
Each year 2018-2026, cutoffs and the 75k-gate search use only earlier years; selected gates trade that year.
- Strict rule (gates passing the correction): no survivors in any year until 2026 (63 trades, +0.10R).
- Loose rule (top 10 by t-stat): 3,697 trades, -0.032R per trade, positive 2 of 9 years.
- So the gate METHOD, run as it would be in real time, did not produce an edge. Families A and B were
  picked from the 2015-2022 survivors partly BECAUSE they held up on 2023-2026 (the survivors as a group
  averaged ~0 there), so their 2023-2026 result is not a clean test. Only forward data can confirm them.

### Adaptive gates, short memory (`scripts/gold_adaptive.py`)
Each month 2016-2026: pick the top 1/5/10 gates using only the last 3/6/12 months of gold setups (both sides),
trade them next month; or keep them until they lose a month ("ride"). 36 variants: all negative
(-0.03R to -0.16R per trade, median -0.085R). Shorter memory was worse (3 months ~-0.12R, 12 months ~-0.06R),
better than taking every setup (-0.11R to -0.18R) but never positive. What worked last quarter in gold
setups does not keep working next month.

### Micro gold futures vs spot (`scripts/gold_futures_check.py`)
Yahoo MGC=F 5-minute bars (Oct 15 - Dec 24 2026) vs Dukascopy spot at the same resolution. Basis $2-25.
15-minute returns correlate 0.990. IFVG setups: 95% same direction, 88% same direction and entry within 15 min,
matching trades end the same way 96% of the time. Volume correlates only 0.73 (exchange vs broker tick volume).
Family A picks nearly the same trades (26 of 28-29); family B overlaps less (27 of 34-41) because it uses volume.
Spot is a good stand-in for MGC; family B needs real futures volume history to confirm. A daily job now archives
Yahoo MGC/GC bars so futures history builds up going forward.

## Popular gold-trader setups (Dec 26)
Six setups traders post for gold, coded as described and run on 2015-2026 spot gold with MGC costs (`scripts/gold_trader_setups.py`):
Asian range breakout at London, Judas swing (Asian sweep reversal), NY opening range (15/30/60m from 08:20 ET), the 8PM range breakout, ICT Silver Bullet (10-11 ET sweep + FVG), prior-day high/low sweep.
Best: Asian range breakout, stop at the other side, 2R: +0.009R per trade, 7 of 12 years positive (break-even). All others negative; Judas swing -0.37R, 8PM -0.21R (0 of 12 years).
Tweaks (`scripts/gold_trader_setups_tweak.py`): 55 filters (range size, side, weekday). 1 passed both periods (ARB wide range: +0.07R train, +0.002R holdout) - what chance alone gives.

## Three ideas with a reason first (Dec 26, pre-registered in reports/gold_reasons_prereg.md)
Run once each, `scripts/gold_reasons.py`, results in `reports/gold_reasons.csv`.
1. London fix fade: failed (PM fix 0 of 12 years positive; AM fix negative 2015-22).
2. News follow-through at 8:30 / 14:00 ET: failed (negative 2023-26).
3. 60-day trend, long/short on daily closes: passed. Positive both periods, 9 of 12 years, 2026 +$5,695 per MGC
   while buy-and-hold lost. But worst drawdown on 1 MGC was $11,485, and 2015-22 was weak (+$3,600 over 8 years).

## Last 60 days dissected (Oct 16 - Dec 24 2026), `scripts/gold_60d_dissect.py`, `scripts/gold_60d_clues.py`
Gold fell 4174 -> 3636 in 22 swings of 2%+ (11 down, 11 up). 19 variables measured before each hour's next-4h move: none had a link above 0.06.
Clues tested in real time: RSI extremes (made $1,696/MGC in the 60 days, lost in 12 of 12 years); 10-11am ET with trend ($3,280 in the 60 days, positive 2 of 12 years).
Learn-on-60-days, trade-the-next-60, repeated 60 times since 2015: next window positive 9 of 60, -0.45 pts/trade.

## Six pre-registered rounds on gold, incl. 22 years of real GLD prices (Dec 26)
Plan and pass rules: `reports/gold_eastwest_prereg.md`. Scripts: `gold_eastwest`, `gold_round2`, `gold_combo`, `gold_gld`, `gold_nightday`, `gold_final`.
- REAL EFFECT: GLD gains come while the US market is closed: +4.2 bps a night (t 3.8, 2004-2026, positive in all three periods); day session about 0.
- No rule passed. "Overnight after a US up day" is no better than random nights on GLD. Night-long/day-short with 60d trend: Sharpe 0.46 vs 0.63-0.67 for sized buy-and-hold.
- Closest: long GLD nights only while the 60d trend is up: 5.8%/yr after 1 bp per trade, worst drop 33%. At 3 bps it falls to 2.6%/yr.
- DOWNGRADE of the 60-day long/short trend rule: on 22 years of GLD it made 4.8%/yr with a 47% worst drop; its shorts lost 2.9%/yr. 2015-2026 alone flattered it.
- CORRECTION: the prior-day sweep test in "Popular gold-trader setups" had a date bug and never traded. Fixed: 1R -0.13R, 2R -0.08R per trade.

## Gold trades that do not need a direction call (Dec 26), plan in `reports/gold_structural_prereg.md`
Nothing passed. Scripts: `gold_structural.py`, `gold_miners.py`, `gold_puts.py`. Data: branches `gx-*`.
- Miners (GDX) long night / short day: +30%/-25% a year with official open prices is a data mirage. On real minute prices both sides after costs: -4.8 bp a day, -17% a year.
- Iron condors on GLD: about zero (+0.65% of risk a month, t 0.3), negative 2023-26. An apparently perfect put-side result was one lucky start day out of 21.
- Put spreads (all start days, marked daily): +25% of risk a year, worst drop 210% of risk; beyond plain gold exposure t 1.0; gone if option vol is 2 points lower. Model credit 1.48 vs real quotes 1.49-1.57 on Dec 24.
- Shorting both leveraged funds: loses with a 5% borrow cost in 2023-26. Fading crowded futures positions: zero. Miners-vs-gold gaps: zero.
- Confirmed on separate GLD minute data since 2017: nights +4.9 bp before costs (t 3.0, 8 of 10 years up), day session zero.

## Best return on capital in gold (Dec 26), rule in `reports/gold_sized_trend_rule.md`
- Works better than holding: long-or-cash gold sized by swings and by share of 20/60/120/250-day trends up. 12.7%/yr vs 9.8% (2005-26), and 7.3% vs 3.0% on untouched 1975-2004, where cash made 6.9%.
- Failed: buying options with the trend (t 0.1), selling at-the-money spreads with the trend (t 0.2), 66 daily patterns (2 of 132 passed, about luck), January effect (3.7% avg since 2005, but up only 13 of 30 in 1975-2004).

## Thesis exam of the sized gold rule (Dec 26): 6 of 7 marks, verdict "supported", not "proven"
Marks `reports/gold_thesis_prereg.md`, results `reports/gold_thesis_results.txt`. Untouched daily prices 1976-2004: rule 9.0%/yr, hold 4.0%, cash 7.0%;
timing beat 99.2% of random dates (99.5% on 2005-26). Joined 1976-2026: +4.5%/yr that holding gold cannot explain, t 2.98.
Failed mark 7: sizing alone is worse than holding in 1976-2004 (-0.3%/yr). The trend brake does the work. Costs of 0.1% a side cut the old result below cash.
Paper run: `paper/gold/README.md`, marks `reports/gold_paper_marks.md`.

## One million tweaks of the sized gold rule (Dec 26): none adopted
Marks `reports/gold_million_prereg.md`, results `reports/gold_million_results.txt`, code `scripts/gold_million.py`. All three marks failed.
- Best 1,000 picked on 1976-2004 and judged on 2006-2026: 9.2%/yr at holding's risk, current rule 11.1%. Reverse direction: 6.9% vs 9.0%.
- Re-picking the best 1,000 every January, 1996-2026: 8.2% vs 9.3% for leaving the rule alone.
- Rank link between eras -0.11: what tuned well in one era did not tune well in the other. 1.1% beat the rule in both eras, no more than chance.
- On 2006-2026 the best version (+0.85 of 100k) is no better than the best found on scrambled gold (+0.62 to +0.89).

## Printers for 2026: stocks, crypto, leverage (Dec 26): 20 ideas, none passed all marks
Plan `reports/printers2026_prereg.md`; code `scripts/printers2026.py`, `printers_stocks.py`, `printers_stack.py`. SPY made about 10% in 2026.
- Biggest 2026 winner: last month's top 20 S&P 500 stocks, weekly, +36%. Per risk 0.10 before 2026, so not pickable in advance.
- Best pickable: STACK of the five ideas above 0.4 per risk to Dec 2025 (ten-market trend, TQQQ + frozen rule, 12-month momentum, week-loser bounce, fund leaders).
  At 25% swings: 2026 +18%, 2016-26 18%/yr, worst drop 38%, per risk 0.66 (mark was 0.8). Chosen fresh each January since 2019 it made only 9%/yr.
- Hedged against the market the stack has no reliable edge (2.7%/yr, t 0.8): most of the return is the stock market plus leverage.
- Crypto: trend long/short +10% in 2026 with a 72% past drop; leaders minus laggards -46%.
- Stock tests use true members on each day, but prices are missing for 25% of 2016 members and 1% of 2026 members, so old stock results are flattered.

## GitHub strategies (Dec 26): one real lead, the Nasdaq "noise area" day-trading rule
Marks `reports/github_prereg.md`; code `scripts/noise_area.py`, `scripts/github_combo.py`; results `reports/noise_area.csv`. Rule: Zarattini, Aziz, Barbon 2024, rebuilt from the published description.
- Nasdaq index 2015-26, max 4x, 0.5 bp a side: 15%/yr, worst drop 19%, per risk 1.05, 2026 +11%, long and short. Real QQQ prices since 2017 (max 2x): 17%/yr, drop 15%, day link 0.98.
- Weaker since publication (May 2024): per risk 0.45 to 0.77 depending on size and prices; one minute late plus 1 bp cost it is about zero. S&P faded; fails on gold, silver, oil, copper after costs.
- COMBO, fixed weights (noise max 2x + half gold rule + half TQQQ rule), real QQQ since 2017: 36%/yr, drop 17%, 2026 +5% (below SPY's 10%).
- IBS dip buying at 3x: 21%/yr, drop 39%, no better than holding QQQ for the risk. NostalgiaForInfinity and other public crypto bots: only judged from intoApex's forward test.

## Daily and weekly payers (Dec 26): TWO SHIFTS on QQQ passes, paper run live
Rule `reports/two_shifts_rule.md`, plan `reports/daily_printers_prereg.md`, code `scripts/two_shifts.py`, paper `paper/shifts/README.md`.
- Day shift (noise area, long/short) and night shift (close to 09:31) have a link of 0.00. Real QQQ since 2017: 31.8%/yr, drop 17%, 62% of weeks up, $54 average week per $10,000, 2026 +21%. Double cost and a minute late: 22%/yr, $40 a week.
- Failed on both indices: 5-minute opening range, last half hour, big-day chase, VWAP rider, gap fade. Stocks-in-play breakout not run here: others' 2026 tests lose after costs, so the download was cancelled.
- The live Yahoo feed matched the test data on the 3 comparable days to within 0.04 points.

## One million tweaks of Two Shifts, and more shifts (Dec 26)
Plan `reports/shifts_million_prereg.md`, results `reports/shifts_million_results.txt`, code `scripts/shifts_million.py`, `more_shifts.py`, `three_shifts.py`.
- Million tweaks: none adopted. Best 1,000 of 2015-20 on 2021-26: per risk 0.65 vs 1.29 for the frozen rule; reverse 1.13 vs 1.40; re-picked yearly 1.16 vs 1.49. Rank link -0.02. The middle random version scored 0.72 on 2021-26, so the frozen rule may be partly lucky.
- The day rule fails off the Nasdaq: basket of 6 funds and 8 stocks -0.53 per risk in 2023-25. Night baskets add nothing beyond QQQ. (SMH was left out: early files missing.)
- Adding half the gold rule: higher return but weaker in 2026 (17% vs 21%), not adopted.
- Size: day 3x / night 1.5x gives 47%/yr with a 25% drop ($78 a week per $10,000, $51 in 2026). Paper traded next to the original.

## Keep looking (Dec 26): 13 new ideas and 8 foreign markets, none passed
Plan `reports/new_payers_prereg.md`; code `scripts/new_payers.py`, `scripts/world_shifts.py`, `scripts/shifts_netting.py`.
- S&P 500 stocks (true members): night winners, tug of war, gap flips, one-day flips: all fail at 2 bp a side, collapse at 5 bp. Turn of month QQQ +4%/yr (t 1.5), Fed days about zero.
- Crypto weekend trend 23%/yr since 2017 (t 2.8), fading: 0.34 per risk in 2024-26, -13.5% in 2025. 21-23 UTC hours lose after fees. Noise area on crypto loses.
- Frozen day rule in Germany, UK, France, Euro 50, Japan, Hong Kong, Australia, China: basket 0.69 per risk BEFORE costs, negative at 1 bp a side. Supports the pattern being real; only the Nasdaq version clears its costs.
- Netting the 16:00 trade when the day shift ends long: small free saving, see script.

## Forced flows (Dec 26): SNAPBACK passes on fresh stocks, added to the paper run
Rule `reports/snapback_rule.md`, plan `reports/forced_flows_prereg.md`, code `scripts/snap_real.py`, `scripts/snap_glitch.py`, `scripts/forced_flows.py`.
- Pension month-end rebalancing (SPY vs IEF, last 5 days): positive in every period since 2003, t 3.4, but only about 4%/yr since 2023. Riding 2x funds into the close: loses.
- Odd-lot tenders: real and small. SEC search refused our download (403), so no own history. On Dec 24: GTE $9.95 = its floor, BARK $9.49 vs $9.50, SEER $1.95 vs $2.05 closing Dec 29.
- Bitcoin cash-and-carry pays about 3% in 2026 by published figures, below Treasury bills: skipped.

## Big movers and stacking (Dec 26): nothing new passed
Plan `reports/movers_prereg.md`; code `scripts/movers.py`, `movers_snap.py`, `fund_markets.py`, `full_stack.py`; search `reports/movers_search.csv`.
- 280 ride/fade versions through the day on big movers: 1 passed step one, 0 on fresh stocks. (Two of the 24 chosen fresh stocks had no data.)
- Snapback on 22 fresh ordinary stocks fails; on 10 leveraged-fund markets about zero. Snapback stays limited to its 13 stocks.
- Skipping the QQQ night after a late rise on big days: better in 3 of 4 periods, mark was 4.
- Adding the month-end trade: $81 to $84 a week, but not better in 2026 or 2017-22: not adopted.
- Two Shifts + Snapback, average profit cut in half: about $42 a week per $10,000, 13% chance of a losing year.

## Strictly math: sizing (Dec 26)
Plan `reports/sizing_math_prereg.md`, rule `reports/math_sizes_rule.md`, code `scripts/sizing_math.py`, `scripts/sizing_doubt.py`. No new signals. After shrinking every edge for luck and later evidence, the best sizes give about $76 a week per $10,000 against $53 at base sizes, with a 4.5% chance of a 25% drop in a year. Paper traded from day 1.

## Strictly math, part 2: paydays (Dec 26)
Plan `reports/payout_math_prereg.md`, rule `reports/payday_rule.md`, code `scripts/payout_math.py`, `scripts/payout_days.py`. Taking 75% of new profit averages $67 a week per $10,000 against $22 for a fixed weekly amount at similar safety, but pays in only about 28% of weeks. Shrinking size after losses failed its mark. Payday tracked in the paper run from day 1.

## Eight new causes (Dec 27): the JANUARY FUND TRADE passes, seven fail
Plan and results `reports/causes_prereg.md`, rule `reports/january_rule.md`, code `scripts/causes.py`, `scripts/causes_local.py`, `scripts/cef_break.py`, `scripts/cef_lazy.py`. Passed: 20 most beaten-down closed-end funds from late December to late January, +2.7% hedged on average, 14 of 18 up. Paper run Dec 28 to Jan 25 in `paper/january/`.
Failed: S&P 500 losers in January, Asian funds after home close, dividend chasers, earnings run-up / night / drift, Treasury auctions, leveraged-fund decay, VIX roll. A weekly closed-end fund trade makes about 10% a year before costs but fails after them (t 1.7 at 10 bp).

## Same-day causes (Dec 27): eight tests, none pass, SNAPBACK DOWNGRADED
Plan and results `reports/dayclock_prereg.md`, code `scripts/dayclock.py`, `scripts/inplay.py`, `scripts/snap_everywhere.py`, `scripts/snap_hedged.py`, `scripts/snap_demote.py`. Failed: opening-range breakout on stocks in play (1,500 stocks, last 60 days, and 42 stocks since 2021: loses before costs), Bitcoin fixing hour, stock twins, oil report, closed-end fund extremes, Treasury auction days.
Snapback does not spread to other stocks with 2x funds, and over half its profit was market direction. Plan of record is Two Shifts alone, about $38 a week per $10,000; earlier numbers with Snapback ($76, $67) were too high.

## Flow math (Dec 28): order flow measured for the first time, not tradable
Plan and results `reports/flow_math_prereg.md`, code `scripts/flow_math.py`, `scripts/fetch_flow.py`; 0DTE thesis notes `reports/zerodte_prereg.md`. Six years of signed crypto order flow, one-minute: a normal burst moves price 4 to 8 bp in the same minute and about zero after it. Trading models on flow, on nine markets for the Nasdaq, and on multi-day flow all fail after costs.

## The math exam (Dec 28): 90 methods, no winner
Rules and results `reports/math_exam_prereg.md`, grades `reports/math_exam_grades.csv` and `reports/math_exam_slow.csv`, code `scripts/math_exam.py`, `math_grade.py`, `math_more.py`, `math_last.py`. Eleven branches of math, 32 funds plus 68 fresh funds, 2017-2026 judged against holding everything and a luck line: 0 winners, 1 helped slightly, 54 hurt, 35 did nothing. Math forecasts the size of swings (30-46% a month ahead), not direction (under 0.5%). Trading costs kill the few real short-term signals. No betting system creates an edge.

## New information (Dec 28): dealers, short sellers, open interest, futures positions, the crypto crowd
Plan and results `reports/newinfo_prereg.md`, code `scripts/newinfo.py`, `scripts/gex_test.py`, `scripts/crowd_test.py`. No pass. Dealer gamma (data: SqueezeMetrics, https://squeezemetrics.com/monitor/dix) helps the day shift but misses its mark (t 1.8). FINRA short volume, forced crypto liquidations and CFTC positions fail. Betting against Binance's retail accounts is a real but small and fading effect: t 2.1 on 48 fresh coins, +6.5% a year, flat in 2024 and 2026.
