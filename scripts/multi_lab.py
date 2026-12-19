"""Multi-strategy portfolio: combine uncorrelated return engines, then lever the whole thing.

Engines (all rules fixed in advance, net of costs, daily):
  CRYPTO  C5 on BTC+ETH (Coinbase perps costs)                    from 2017-07
  VOL     SVXY when VIX/VIX3M < 0.95 and VIX < 30, else T-bills (BIL)  from 2011-10
  SECTOR  top 3 of 9 S&P sectors by 6-month return, monthly; IEF if SPY < 200-day avg
  DIP     SPY RSI(2) dip-buy (1x)
Combination: inverse-volatility weights from the trailing 252 days (no lookahead), then scaled to a
portfolio volatility target. Borrowing above 1x costs 5%/yr.
Then a 10,000-path block bootstrap: what does one year look like for $10,000?
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import spy_lab as S  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOLD = pd.Timestamp("2025-12-19")
SIDE = 0.0002


def ld(t):
    d = pd.read_csv(os.path.join(ROOT, "data", f"{t}_1d.csv.gz"), index_col=0, parse_dates=True)
    return d.adj_close if "adj_close" in d else d.close


def engine_crypto(dates):
    import universe_lab as U
    a = U.DATA["ETH"].index[0] + pd.Timedelta(days=220)
    eq, _, _ = U.portfolio("C5", ["BTC", "ETH"], a, U.DATA["BTC"].index[-1] + pd.Timedelta(hours=1))
    d = eq.resample("1D").last()
    d.index = d.index.tz_localize(None)
    return d.reindex(dates, method="ffill").pct_change()


def engine_vol(dates):
    svxy, bil = ld("SVXY").pct_change(), ld("BIL").pct_change()
    vix, v3 = ld("VIX"), ld("VIX3M")
    on = ((vix / v3) < 0.95) & (vix < 30)
    pos = on.astype(float).shift(1)
    r = pos * svxy + (1 - pos) * bil.fillna(0) - pos.diff().abs() * SIDE
    return r.reindex(dates)


def engine_sector(dates):
    secs = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB"]
    px = pd.DataFrame({s: ld(s) for s in secs}).dropna()
    spy, ief = ld("SPY").reindex(px.index), ld("IEF").reindex(px.index)
    mom = px.pct_change(126)
    month_end = px.index.to_series().groupby(px.index.to_period("M")).max()
    w = pd.DataFrame(0.0, index=px.index, columns=secs + ["IEF"])
    for dt in month_end:
        if pd.isna(mom.loc[dt]).all():
            continue
        if spy.loc[dt] < spy.loc[:dt].tail(200).mean():
            w.loc[dt, "IEF"] = 1.0
        else:
            w.loc[dt, mom.loc[dt].nlargest(3).index] = 1 / 3
    is_me = pd.Series(w.index.isin(month_end.values), index=w.index)
    w = w[is_me].reindex(w.index).ffill().fillna(0).shift(1)
    rets = pd.concat([px.pct_change(), ief.pct_change().rename("IEF")], axis=1)
    r = (w * rets).sum(axis=1) - w.diff().abs().sum(axis=1) * SIDE
    return r.reindex(dates)


def engine_dip(dates):
    d = S.load("SPY")
    return S.run(d, S.strategies(d)["RSI(2) dip-buy 1x"]).reindex(dates)


def combine(R, target_vol, borrow=0.05):
    vol = R.rolling(252, min_periods=126).std().shift(1) * np.sqrt(252)
    w = (1 / vol).div((1 / vol).sum(axis=1), axis=0)
    base = (w * R).sum(axis=1)
    pvol = base.rolling(126, min_periods=63).std().shift(1) * np.sqrt(252)
    lev = (target_vol / pvol).clip(upper=4.0)
    r = lev * base - (lev - 1).clip(lower=0) * borrow / 252
    return r.dropna(), lev


def stats(r):
    eq = (1 + r).cumprod()
    y = len(r) / 252
    return {"cagr": eq.iloc[-1] ** (1 / y) - 1, "sharpe": r.mean() / r.std() * np.sqrt(252),
            "max_dd": float((1 - eq / eq.cummax()).max()),
            "worst_yr": float(((1 + r).groupby(r.index.year).prod() - 1).min())}


def bootstrap(r, start=10000, days=252, n=10000, block=21, seed=7):
    rng = np.random.default_rng(seed)
    x = r.values
    ends = []
    for _ in range(n):
        path = []
        while len(path) < days:
            i = rng.integers(0, len(x) - block)
            path.extend(x[i:i + block])
        ends.append(start * np.prod(1 + np.array(path[:days])))
    ends = np.array(ends)
    return {"median_end": np.median(ends), "p5_end": np.percentile(ends, 5), "p95_end": np.percentile(ends, 95),
            "P(gain>=$36.5k)": float((ends - start >= 36500).mean()), "P(loss>25%)": float((ends < 0.75 * start).mean())}


def main():
    dates = ld("SPY").index
    R = pd.DataFrame({"CRYPTO": engine_crypto(dates), "VOL": engine_vol(dates),
                      "SECTOR": engine_sector(dates), "DIP": engine_dip(dates)})
    R = R[R.index >= pd.Timestamp("2017-08-01")].dropna()
    pd.set_option("display.width", 220)
    print("window", R.index[0].date(), "->", R.index[-1].date())
    print("\nEach engine alone (1x), research period to Dec 2025:")
    print(pd.DataFrame({c: stats(R[c][R.index < HOLD]) for c in R}).T.round(3).to_string())
    print("\nCorrelations:")
    print(R.corr().round(2).to_string())
    rows = []
    for tv in (0.10, 0.20, 0.30, 0.40, 0.60):
        r, lev = combine(R, tv)
        res, ho = r[r.index < HOLD], r[r.index >= HOLD]
        s = stats(res)
        rows.append({"target_vol": tv, **s, "avg_leverage": float(lev[lev.index < HOLD].mean()),
                     "holdout_ret": float((1 + ho).prod() - 1), "holdout_dd": stats(ho)["max_dd"],
                     "$/day yr1 on $10k": s["cagr"] * 10000 / 365, **bootstrap(res)})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(ROOT, "reports", "multi_lab.csv"), index=False)
    print("\nCombined portfolio at different risk levels (bootstrap = one year from $10,000):")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
