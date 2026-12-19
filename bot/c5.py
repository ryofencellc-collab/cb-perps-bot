"""C5: the pre-registered production strategy (see reports/preregistration.md).

Blend of three trend signals, computed once per UTC day from completed daily candles:
  C1  trend ensemble: mean sign of 7/14/30/60/90/180-day returns, ETH only trades with BTC's
      trend, short side scaled to 30%
  C2  moving-average ensemble: share of 10/20/50/100/200-day MAs price is above, long only
  C3  EWMAC at 5 speeds (Baz et al. style), same overlays as C1
Final signal = average of the three, in [-1, 1]. Size = signal x min(3, 25% / realized vol).
"""
import math

import numpy as np
import pandas as pd

from bot import lab as L

VOL_TARGET = 0.25
BAND = 1.0
MAX_LEVERAGE = 3.0
# Coinbase US perp-style futures (contract sizes from Coinbase's spec pages; prefixes are verified only for
# BIP/ETP/SLP/XPP/DOG — confirm the rest with `python -m bot.live --check` before going live)
ALL_MARKETS = {
    "BTC": {"product": "BTC-USD", "contract_size": 0.01, "perp_prefix": "BIP"},
    "ETH": {"product": "ETH-USD", "contract_size": 0.10, "perp_prefix": "ETP"},
    "XRP": {"product": "XRP-USD", "contract_size": 500, "perp_prefix": "XPP"},
    "SOL": {"product": "SOL-USD", "contract_size": 5, "perp_prefix": "SLP"},
    "DOGE": {"product": "DOGE-USD", "contract_size": 5000, "perp_prefix": "DOG"},
    "LINK": {"product": "LINK-USD", "contract_size": 50, "perp_prefix": "LNK"},
    "XLM": {"product": "XLM-USD", "contract_size": 5000, "perp_prefix": "XLP"},
    "BCH": {"product": "BCH-USD", "contract_size": 1, "perp_prefix": "BCP"},
    "AVAX": {"product": "AVAX-USD", "contract_size": 10, "perp_prefix": "AVP"},
    "LTC": {"product": "LTC-USD", "contract_size": 5, "perp_prefix": "LCP"},
}
TEN = list(ALL_MARKETS)
MARKETS = {k: ALL_MARKETS[k] for k in ("BTC", "ETH")}


def _c1(d, ref=None):
    s = L.s_tsmom_ens(d, d)
    if ref is not None:
        s = L.o_agree(s, ref)
    return L.o_long_bias(s, 0.3)


def _c2(d):
    return L.s_ma_ens(d, d).clip(lower=0)


def _c3(d, ref=None):
    s = L.s_ewmac(d, d, speed="all")
    if ref is not None:
        s = L.o_agree(s, ref)
    return L.o_long_bias(s, 0.3)


def signals(daily_by_sym):
    """daily_by_sym: {sym: daily OHLC DataFrame of COMPLETED days}. Returns {sym: Series in [-1,1]}."""
    btc = daily_by_sym["BTC"]
    ref1, ref3 = L.s_tsmom_ens(btc, btc), L.s_ewmac(btc, btc, speed="all")
    out = {}
    for sym, d in daily_by_sym.items():
        alt = sym != "BTC"
        s = (_c1(d, ref1 if alt else None) + _c2(d) + _c3(d, ref3 if alt else None)) / 3
        out[sym] = s.clip(-1, 1)
    return out


def realized_vol(hourly_close):
    return float(hourly_close.pct_change().iloc[-24 * 30:].std() * math.sqrt(8760))


# name -> (annual vol target, markets, starting paper equity, max leverage)
PROFILES = {
    "normal": (0.25, ["BTC", "ETH"], 1000.0, 3.0),
    "aggressive": (0.40, ["BTC", "ETH"], 1000.0, 3.0),
    "max": (0.60, ["BTC", "ETH"], 1000.0, 3.0),
    "ten": (0.25, TEN, 10000.0, 3.0),
    "ten40": (0.40, TEN, 10000.0, 3.0),
    # "go wild": highest-growth setting found in scripts/frontier.py (100% vol, up to 5x). Expect ~45% drops.
    "wild": (1.00, TEN, 10000.0, 5.0),
}


def target_contracts(sig, equity, price, contract_size, vol, vol_target=VOL_TARGET, max_lev=MAX_LEVERAGE):
    """Mirror of the backtest engine's sizing (bot/lab.py::_engine)."""
    if equity <= 0 or sig == 0 or not np.isfinite(sig) or not np.isfinite(vol) or vol <= 0:
        return 0
    per = price * contract_size
    raw = sig * min(max_lev, vol_target / vol) * equity / per
    k = int(round(abs(raw)))
    if k == 0 and abs(raw) >= 0.35:
        k = 1
    k = min(k, int(max_lev * equity // per))
    return k if raw > 0 else -k


def should_trade(cur, tgt):
    if tgt == cur:
        return False
    flip = (tgt > 0 and cur <= 0) or (tgt < 0 and cur >= 0) or (tgt == 0 and cur != 0)
    return flip or abs(tgt - cur) >= max(1, BAND * abs(cur))


def completed_daily(hourly_or_daily, now):
    """Drop the current (incomplete) UTC day."""
    today = pd.Timestamp(now).tz_convert("UTC").floor("1D")
    return hourly_or_daily[hourly_or_daily.index < today]
