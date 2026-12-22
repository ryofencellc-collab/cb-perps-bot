"""C5's frozen trend rules, unchanged, applied to markets they were never designed on.

Per market, at each daily close: C1 = mean sign of 7/14/30/60/90/180-day returns (shorts at 30%),
C2 = share of 10/20/50/100/200-day averages price is above (long only), C3 = EWMAC 5 speeds (shorts at 30%).
Signal = average. Weight = signal x min(3, 25% / 60-day realized vol). Held to the next close.
Costs per side: ETFs 0.02%, gold 0.01%, crypto 0.13%. Sleeves equal-risk, portfolio scaled to 15% vol
using trailing vol only. Nothing is tuned here.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "reports")
COINS = ["BTC", "ETH", "SOL", "XRP", "LTC", "BCH", "LINK", "DOT", "AVAX", "DOGE"]
SLEEVES = {"equity": ["SPY", "QQQ", "IWM"], "bonds": ["TLT", "IEF"],
           "sectors": ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]}


def c5_signal(c):
    c1 = sum(np.sign(c.pct_change(h)).fillna(0) for h in (7, 14, 30, 60, 90, 180)) / 6
    c1 = c1.where(c1 > 0, c1 * 0.3)
    above = sum((c > c.rolling(m).mean()).astype(float) for m in (10, 20, 50, 100, 200)) / 5
    c2 = (2 * above - 1).clip(lower=0)
    c2[c.rolling(200).mean().isna()] = 0
    vol = c.diff().ewm(span=36, min_periods=20).std()
    c3 = 0
    for s, l in [(2, 8), (4, 16), (8, 32), (16, 48), (32, 96)]:
        x = (c.ewm(span=s).mean() - c.ewm(span=l).mean()) / vol
        c3 = c3 + np.tanh(x / x.abs().ewm(span=365, min_periods=60).mean())
    c3 = (c3 / 5).clip(-1, 1)
    c3 = c3.where(c3 > 0, c3 * 0.3)
    return ((c1 + c2 + c3.fillna(0)) / 3).clip(-1, 1)


def run_market(c, cost, ann):
    r = c.pct_change()
    s = c5_signal(c)
    vol = r.rolling(60, min_periods=40).std() * np.sqrt(ann)
    w = (s * (0.25 / vol).clip(upper=3)).fillna(0)
    pnl = w.shift(1) * r - w.diff().abs().fillna(0) * cost
    return pnl.fillna(0), r.fillna(0)


def stats(x, ann):
    x = x.dropna()
    if len(x) < 50 or x.std() == 0:
        return dict(sharpe=np.nan, ann_ret=np.nan, ann_vol=np.nan, maxdd=np.nan)
    eq = (1 + x).cumprod()
    return dict(sharpe=x.mean() / x.std() * np.sqrt(ann), ann_ret=eq.iloc[-1] ** (ann / len(x)) - 1,
                ann_vol=x.std() * np.sqrt(ann), maxdd=(1 - eq / eq.cummax()).max())


def main():
    rows, sleeve_pnl = [], {}
    # ETFs (trading days)
    for sl, syms in SLEEVES.items():
        parts = []
        for s in syms:
            d = pd.read_csv(os.path.join(ROOT, "data", f"{s}_1d.csv.gz"), parse_dates=["date"]).set_index("date")
            d = d[d.index >= "2005-01-01"]
            p, r = run_market(d["adj_close"], 0.0002, 252)
            rows.append(dict(market=s, sleeve=sl, start=p.index[0].date(), **stats(p, 252),
                             **{f"hold_{k}": v for k, v in stats(r, 252).items()}))
            parts.append(p)
        sleeve_pnl[sl] = pd.concat(parts, axis=1).mean(axis=1)
    # gold (spot, daily closes at 17:00 ET)
    m1 = gold.load_m1()
    g = m1.set_index("et")["c"].groupby((m1["et"] - pd.Timedelta(hours=18)).dt.normalize().to_numpy()).last()
    g.index = pd.DatetimeIndex(g.index) + pd.Timedelta(days=1)
    p, r = run_market(g, 0.0001, 252)
    rows.append(dict(market="GOLD", sleeve="gold", start=p.index[0].date(), **stats(p, 252),
                     **{f"hold_{k}": v for k, v in stats(r, 252).items()}))
    sleeve_pnl["gold"] = p
    # crypto (calendar days, from hourly)
    parts = []
    for s in COINS:
        d = pd.read_csv(os.path.join(ROOT, "data", f"{s}-USD_1h.csv.gz"))
        d.index = pd.to_datetime(d["time"], utc=True).dt.tz_localize(None)
        c = d["close"].resample("1D").last().dropna()
        p, r = run_market(c, 0.0013, 365)
        rows.append(dict(market=s, sleeve="crypto", start=p.index[0].date(), **stats(p, 365),
                         **{f"hold_{k}": v for k, v in stats(r, 365).items()}))
        parts.append(p)
    sleeve_pnl["crypto"] = pd.concat(parts, axis=1).mean(axis=1)

    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(OUT, "trend_everywhere_markets.csv"), index=False)
    pd.set_option("display.width", 220)
    print(per.round(3).to_string(index=False))

    # combine sleeves on business days (crypto weekend P&L summed into the next business day)
    bd = pd.bdate_range("2007-01-01", "2026-12-22")
    S = {}
    for k, v in sleeve_pnl.items():
        v = v[v.index >= "2007-01-01"]
        S[k] = v.groupby(bd[np.clip(bd.searchsorted(v.index), 0, len(bd) - 1)]).sum().reindex(bd).fillna(0)
    S = pd.DataFrame(S)
    S.loc[S.index < "2016-01-01", "crypto"] = np.nan          # BTC history starts Dec 2016
    S.loc[S.index < "2015-01-05", "gold"] = np.nan
    # equal risk across available sleeves, each scaled by its trailing 1-year vol, portfolio to 15% vol
    inv = 1 / (S.rolling(252, min_periods=120).std() * np.sqrt(252))
    wts = inv.div(inv.sum(axis=1), axis=0).shift(1)
    port = (S * wts).sum(axis=1, min_count=1)
    pv = port.rolling(252, min_periods=120).std().shift(1) * np.sqrt(252)
    port = (port * (0.15 / pv).clip(upper=3)).dropna()
    port = port[port.index >= "2008-01-01"]
    corr = S.dropna().corr().round(2)
    print("\nsleeve correlations (2016+):\n", corr.to_string())
    out = []
    for name, x in list(S.items()) + [("PORTFOLIO", port)]:
        for lbl, lo, hi in [("2008-2026", "2008", "2027"), ("2015-2026", "2015", "2027"), ("2023-2026", "2023", "2027")]:
            y = x.dropna(); y = y[(y.index >= lo) & (y.index < hi)]
            out.append(dict(series=name, period=lbl, **stats(y, 252)))
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(OUT, "trend_everywhere_portfolio.csv"), index=False)
    print("\n", res.round(3).to_string(index=False))
    yr = port.groupby(port.index.year).apply(lambda z: (1 + z).prod() - 1)
    print("\nportfolio by year:\n", yr.round(3).to_string())
    yr.to_csv(os.path.join(OUT, "trend_everywhere_by_year.csv"))


if __name__ == "__main__":
    main()
