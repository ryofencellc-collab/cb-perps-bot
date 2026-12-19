"""SPY / QQQ strategy lab (daily). Signal at today's close, position held over the next day.

Costs (conservative): 0.02% per side when exposure changes; borrowed money (leverage > 1) costs 4%/yr;
leveraged exposure also pays a 0.9%/yr product fee (like SSO/UPRO); idle cash earns 0%.
Leverage is daily-reset, so volatility drag is included.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIDE, BORROW, FEE = 0.0002, 0.04, 0.009


def load(t):
    d = pd.read_csv(os.path.join(ROOT, "data", f"{t}_1d.csv.gz"), index_col=0, parse_dates=True)
    d["ret"] = d.adj_close.pct_change()
    return d.dropna(subset=["ret"])


def rsi(c, n=2):
    x = c.diff()
    up = x.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-x.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def run(d, expo):
    """expo: Series of exposure decided at close t (0..L). Returns daily strategy returns."""
    e = expo.reindex(d.index).fillna(0).shift(1).fillna(0)
    lev_extra = (e - 1).clip(lower=0)
    r = e * d.ret - lev_extra * BORROW / 252 - (e > 1) * e * FEE / 252
    r -= e.diff().abs().fillna(e.abs()) * SIDE
    return r


def overnight(d, lev=1.0):
    on = d.open / d.close.shift(1) - 1
    return (lev * on - 2 * SIDE * lev - max(lev - 1, 0) * BORROW / 252 / 3).fillna(0)


def stats(r):
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1 if eq.iloc[-1] > 0 else -1
    yr = (1 + r).groupby(r.index.year).prod() - 1
    return {"cagr": cagr, "sharpe": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0,
            "max_dd": float((1 - eq / eq.cummax()).max()), "worst_yr": float(yr.min()),
            "exposure": float((r != 0).mean())}


def strategies(d):
    c = d.adj_close
    sma200 = c.rolling(200).mean()
    above = (c > sma200).astype(float)
    r2 = rsi(c)
    # Connors RSI(2): in uptrend, buy RSI2<10 at close; exit when close > 5-day SMA
    sma5 = c.rolling(5).mean()
    pos, rs = 0.0, []
    for i in range(len(c)):
        if pos == 0 and above.iat[i] == 1 and r2.iat[i] < 10:
            pos = 1.0
        elif pos == 1 and c.iat[i] > sma5.iat[i]:
            pos = 0.0
        rs.append(pos)
    rsi2 = pd.Series(rs, index=c.index)
    # C5-style trend blend (long only): trend ensemble + MA ensemble + EWMAC
    t1 = sum(np.sign(c.pct_change(h)).fillna(0) for h in (5, 10, 21, 42, 63, 126)) / 6
    t2 = sum((c > c.rolling(m).mean()).astype(float) for m in (10, 20, 50, 100, 200)) / 5 * 2 - 1
    pv = c.diff().ewm(span=36).std()
    t3 = sum(np.tanh(((c.ewm(span=s).mean() - c.ewm(span=l).mean()) / pv) /
                     ((c.ewm(span=s).mean() - c.ewm(span=l).mean()) / pv).abs().ewm(span=252, min_periods=60).mean())
             for s, l in ((8, 24), (16, 48), (32, 96))) / 3
    trend = ((t1 + t2 + t3) / 3).clip(lower=0)
    vol = d.ret.rolling(20).std() * np.sqrt(252)
    out = {}
    for L in (1, 2, 3):
        out[f"hold {L}x"] = pd.Series(float(L), index=c.index)
        out[f"200-day MA timing {L}x"] = above * L
        out[f"RSI(2) dip-buy {L}x"] = rsi2 * L
        out[f"MA timing + RSI(2) {L}x"] = (above * L).where(rsi2 == 0, L * 1.0)
    for tv, cap in ((0.15, 1), (0.30, 2), (0.45, 3), (0.60, 4)):
        out[f"C5-style trend, {int(tv * 100)}% vol, max {cap}x"] = (trend * (tv / vol)).clip(upper=cap)
    return out


def main(ticker="SPY"):
    d = load(ticker)
    periods = {"full": (d.index[0] + pd.Timedelta(days=300), d.index[-1]),
               "1994-2009": (pd.Timestamp("1994-01-01"), pd.Timestamp("2009-12-31")),
               "2010-2025": (pd.Timestamp("2010-01-01"), pd.Timestamp("2025-12-19")),
               "last 12m": (pd.Timestamp("2025-12-19"), d.index[-1])}
    rows = []
    strats = strategies(d)
    for name, expo in strats.items():
        r = run(d, expo)
        row = {"strategy": name}
        for p, (a, b) in periods.items():
            s = stats(r[(r.index >= a) & (r.index <= b)])
            if p == "full":
                row.update({"cagr": s["cagr"], "sharpe": s["sharpe"], "max_dd": s["max_dd"], "worst_yr": s["worst_yr"]})
            else:
                row[p] = s["cagr"] if p != "last 12m" else (1 + r[(r.index >= a)]).prod() - 1
        row["$/day on $10k (yr 1)"] = row["cagr"] * 10000 / 365
        rows.append(row)
    for L in (1, 2, 3):
        r = overnight(d, L)
        s = stats(r[r.index >= periods["full"][0]])
        rows.append({"strategy": f"overnight only {L}x", "cagr": s["cagr"], "sharpe": s["sharpe"], "max_dd": s["max_dd"],
                     "worst_yr": s["worst_yr"], "1994-2009": stats(r["1994":"2009"])["cagr"],
                     "2010-2025": stats(r["2010":"2025-12-19"])["cagr"],
                     "last 12m": (1 + r[r.index >= periods["last 12m"][0]]).prod() - 1,
                     "$/day on $10k (yr 1)": s["cagr"] * 10000 / 365})
    t = pd.DataFrame(rows).sort_values("cagr", ascending=False)
    t.to_csv(os.path.join(ROOT, "reports", f"{ticker.lower()}_lab.csv"), index=False)
    pd.set_option("display.width", 250)
    print(ticker, d.index[0].date(), "->", d.index[-1].date())
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "SPY")
