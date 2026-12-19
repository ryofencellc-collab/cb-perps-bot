# cb-perps-bot

Systematic trading bot for **Coinbase US perp-style futures** (nano BTC `BIP`, nano ETH `ETP`),
offered by Coinbase Financial Markets, a CFTC-registered FCM. Chosen because it is legal for a
New York resident; Kraken, Binance.US and Hyperliquid are not.

**Rule: no real money until a strategy passes research AND 30 days of paper trading.**

## Pipeline

1. **Research** (`.github/workflows/research.yml`, manual or weekly).
   Pulls 3 years of hourly Coinbase candles. Runs walk-forward tests on 4 strategies × 2 markets:
   parameters are picked on 12 months, then traded blind on the next 3 months, repeated.
   Only the blind (out-of-sample) months count. Writes `reports/research.md` and `reports/gate.json`.
2. **Gate**: a strategy passes only if, out-of-sample:
   60+ trades, profit factor ≥ 1.30, Sharpe ≥ 1.0, max drawdown ≤ 30%,
   positive in ≥ 60% of 3-month folds, and still profitable with **double** the assumed costs.
3. **Paper trading** (`.github/workflows/paper.yml`, hourly). Trades only gate-passed strategies,
   with the same costs as the backtest. State and every fill are committed to `paper/`.
4. **Live** (later, on Railway): `LIVE_TRADING=yes` plus API keys. The code refuses to run live unless
   the gate passed and paper trading shows 30+ days, a profit, and drawdown under 30%.

## Cost model (conservative, in `bot/config.py`)

- 0.10% fee + 0.03% slippage per fill
- 10%/yr funding always charged against us
- Whole contracts only (0.01 BTC, 0.10 ETH). A $1,000 account holds roughly 1–3 BTC contracts.

Confirm the real fee per contract in your Coinbase derivatives account and update `FEE_PER_SIDE`.

## Safety rails

- Max 3x leverage, vol-targeted sizing (40% annual vol)
- Daily loss halt −10% (paper), total drawdown halt −50% from peak
- API key must have **trade** permission only, never withdraw

## Taxes (NY resident)

US regulated futures get Section 1256 treatment: 60% long-term / 40% short-term regardless of
holding period, marked to market at year end, reported on Form 6781. NY State and NYC tax the
gains as ordinary income. Keep `paper/` and Coinbase statements; talk to a tax pro before filing.

## Before going live (checklist)

- [ ] A strategy passes `reports/gate.json` on real data
- [ ] 30+ days of paper trading, profitable
- [ ] Coinbase derivatives account approved, fee tier confirmed, `FEE_PER_SIDE` updated
- [ ] `python -m bot.live --check` lists the correct perp product IDs
- [ ] 1-contract manual open/close test through `bot/live.py`
- [ ] Add daily-loss halt to `bot/live.py` (paper has it; live has drawdown halt only)
- [ ] Deploy to Railway with `LIVE_TRADING=yes`

## Local

```
pip install -r requirements-dev.txt
pytest -q
python scripts/research.py --refresh
python -m bot.trader          # one paper cycle
```
