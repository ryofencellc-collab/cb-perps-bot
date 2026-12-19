"""'Go wild' frontier: how close can any strategy get to $100/day on $10,000 (~365%/yr)?

10 coins x $1,000, Coinbase-perp costs, intrabar liquidation (5% maintenance margin).
Strategy families x leverage settings. Research window Apr 2022 -> Dec 2025, holdout = last 12 months.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import universe_lab as U  # noqa: E402
from bot import lab as L  # noqa: E402

COINS = U.SETS["$10k +XLM BCH AVAX LTC"]
A = pd.Timestamp("2022-04-09", tz="UTC")
H = U.HOLDOUT
END = min(U.DATA[c].index[-1] for c in COINS) + pd.Timedelta(hours=1)
IDX = U.DATA["BTC"].index


def every(hours):
    return lambda idx: np.asarray(idx.hour % hours == 0)


# --- cross-sectional momentum: rank coins weekly by trailing return
def xs_mom(lookback_days, k, long_only=False):
    closes = pd.DataFrame({c: U.DAILY[c].close.set_axis(U.DAILY[c].index.floor("1D")) for c in COINS})
    r = closes.pct_change(lookback_days)
    rank = r.rank(axis=1, ascending=False)
    n = r.notna().sum(axis=1)
    sig = pd.DataFrame(0.0, index=r.index, columns=COINS)
    sig[rank <= k] = 1.0
    if not long_only:
        sig[rank.gt(n - k, axis=0)] = -1.0
    sig = sig.where(r.notna(), 0.0)
    weekly = sig[sig.index.dayofweek == 0].reindex(sig.index).ffill().fillna(0)  # rebalance Mondays
    out = {}
    for c in COINS:
        s = weekly[c].copy()
        s.index = U.DAILY[c].index[:len(s)] if len(U.DAILY[c]) == len(s) else s.index + pd.Timedelta(hours=23)
        out[c] = L.to_hourly(s, U.DATA[c].index)
    return out


def fast_trend_4h(c):
    df = U.DATA[c]
    b = df.close.resample("4h", label="right", closed="left").last().dropna()
    b.index = b.index - pd.Timedelta(hours=1)
    vol = b.diff().ewm(span=36).std()
    s = 0
    for f, l in ((6, 24), (12, 48), (24, 96)):
        x = (b.ewm(span=f).mean() - b.ewm(span=l).mean()) / vol
        s = s + np.tanh(x / x.abs().ewm(span=500, min_periods=50).mean())
    return (s / 3).clip(-1, 1).reindex(df.index).ffill().fillna(0)


def breakout_24h(c):
    df = U.DATA[c]
    hi, lo = df.high.rolling(24).max().shift(1), df.low.rolling(24).min().shift(1)
    sig = pd.Series(np.where(df.close > hi, 1.0, np.where(df.close < lo, -1.0, np.nan)), index=df.index)
    return sig.ffill().fillna(0)


def reversal_1d(c):
    d = U.DAILY[c]
    return L.to_hourly(-np.sign(d.close.pct_change(1)), U.DATA[c].index)


FAMILIES = {
    "C5 (daily trend blend)": ({c: U.c5_parts(c, 0.3) for c in COINS}, U.L.daily_decide),
    "C5 full shorts": ({c: U.c5_parts(c, 1.0) for c in COINS}, U.L.daily_decide),
    "XS momentum 7d top/bottom 3": (xs_mom(7, 3), U.L.daily_decide),
    "XS momentum 30d top/bottom 3": (xs_mom(30, 3), U.L.daily_decide),
    "XS momentum 30d long top 3": (xs_mom(30, 3, long_only=True), U.L.daily_decide),
    "4h fast trend": ({c: fast_trend_4h(c) for c in COINS}, every(4)),
    "24h breakout (hourly)": ({c: breakout_24h(c) for c in COINS}, None),
    "1-day reversal": ({c: reversal_1d(c) for c in COINS}, U.L.daily_decide),
}
LEVERAGE = [(0.25, 3), (0.5, 3), (1.0, 5), (1.5, 10), (2.5, 10)]


def run(sigs, decide_fn, vol, lev, a, b, cost_mult=1.0):
    curves, liq = [], 0
    for c in COINS:
        df = U.DATA[c]
        m = (df.index >= a) & (df.index < b)
        dec = decide_fn(df.index[m]) if decide_fn else None
        eq = L.simulate_liq(df[m], sigs[c][m], U.CS[c], 1000.0, vol, lev, cost_mult=cost_mult, band=0.5, decide=dec)
        liq += int(eq.iloc[-1] <= 0)
        curves.append(eq)
    idx = curves[0].index
    for x in curves[1:]:
        idx = idx.union(x.index)
    eq = sum(x.reindex(idx).ffill().fillna(1000.0) for x in curves)
    return eq, liq


def stats(eq):
    d = eq.resample("1D").last().dropna()
    pnl = d.diff().dropna()
    yrs = len(d) / 365
    cagr = (max(d.iloc[-1], 1) / d.iloc[0]) ** (1 / yrs) - 1
    r = d.pct_change().dropna()
    return {"cagr": cagr, "sharpe": r.mean() / r.std() * np.sqrt(365) if r.std() > 0 else 0,
            "max_dd": float((1 - d / d.cummax()).max()), "final": float(d.iloc[-1]),
            "avg_$_day": float(pnl.mean()), "days_>=$100": float((pnl >= 100).mean()),
            "days_<=-$100": float((pnl <= -100).mean())}


def main():
    rows = []
    for name, (sigs, dec) in FAMILIES.items():
        for vol, lev in LEVERAGE:
            eq, liq = run(sigs, dec, vol, lev, A, H)
            s = stats(eq)
            st, _ = run(sigs, dec, vol, lev, A, H, cost_mult=2.0)
            hq, hliq = run(sigs, dec, vol, lev, H, END)
            hs = stats(hq)
            rows.append({"strategy": name, "vol": vol, "lev": lev, **s, "liquidated_coins": liq,
                         "cagr_2x_cost": stats(st)["cagr"], "holdout_ret": hs["final"] / 10000 - 1,
                         "holdout_dd": hs["max_dd"], "holdout_liq": hliq})
        print("done", name, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(U.ROOT, "reports", "frontier.csv"), index=False)
    pd.set_option("display.width", 260)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
