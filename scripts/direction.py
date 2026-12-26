"""Dissect market direction: which variables, known at the close, predict SPY / BTC over the next
1 week, 1 month, 3 months?  Train: stocks 1994-2012, crypto 2017-2022. Holdout: stocks 2013-2026,
crypto 2023-2026. Rank correlation on non-overlapping samples; Benjamini-Hochberg 5% across all tests;
survivors must keep their sign on the holdout. Survivors -> one equal-weight direction signal -> timing test.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sst

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "reports")
SECT = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
ALTS = ["ETH", "SOL", "XRP", "LTC", "BCH", "LINK", "DOT", "AVAX", "DOGE"]
HALVINGS = pd.to_datetime(["2012-11-28", "2016-07-09", "2020-05-11", "2024-04-19"])


def etf(s, col="adj_close"):
    d = pd.read_csv(os.path.join(ROOT, "data", f"{s}_1d.csv.gz"), parse_dates=["date"]).set_index("date")
    return d[col]


def coin(s):
    d = pd.read_csv(os.path.join(ROOT, "data", f"{s}-USD_1h.csv.gz"))
    d.index = pd.to_datetime(d["time"], utc=True).dt.tz_localize(None)
    return d["close"].resample("1D").last().dropna()


def rsi(c, n):
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=1 / n).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1 / n).mean()
    return 100 - 100 / (1 + up / dn)


def pct_rank(x, n=252):
    return x.rolling(n, min_periods=n // 2).apply(lambda w: (w[:-1] < w[-1]).mean(), raw=True)


def trend_block(c, f, p, horizons, mas):
    lc = np.log(c)
    for h in horizons:
        f[f"{p}momentum_{h}d"] = lc - lc.shift(h)
    for m in mas:
        f[f"{p}vs_{m}d_avg"] = lc - np.log(c.rolling(m).mean())
    f[f"{p}50d_vs_200d_avg"] = np.log(c.rolling(50).mean() / c.rolling(200).mean())
    hi = c.rolling(252, min_periods=126).max(); lo = c.rolling(252, min_periods=126).min()
    f[f"{p}dist_from_1y_high"] = c / hi - 1
    f[f"{p}dist_from_1y_low"] = c / lo - 1
    r = lc.diff()
    f[f"{p}vol_1m"] = r.rolling(21).std() * np.sqrt(252)
    f[f"{p}vol_1m_vs_1y"] = r.rolling(21).std() / r.rolling(252, min_periods=126).std()
    f[f"{p}rsi_2"] = rsi(c, 2); f[f"{p}rsi_14"] = rsi(c, 14)
    f[f"{p}zscore_20d"] = (c - c.rolling(20).mean()) / c.rolling(20).std()
    dn = (r < 0).astype(int)
    f[f"{p}down_streak"] = dn.groupby((dn == 0).cumsum()).cumsum()


def stock_features():
    spy = etf("SPY"); idx = spy.index
    f = pd.DataFrame(index=idx)
    trend_block(spy, f, "", (5, 21, 63, 126, 252), (20, 50, 100, 200))
    vix = etf("VIX", "close").reindex(idx).ffill()
    f["vix"] = vix; f["vix_1y_rank"] = pct_rank(vix); f["vix_change_5d"] = np.log(vix / vix.shift(5))
    f["vix_minus_realized_vol"] = vix / 100 - f["vol_1m"]
    f["vix_vs_vix3m"] = vix / etf("VIX3M", "close").reindex(idx).ffill()
    f["vix9d_vs_vix"] = etf("VIX9D", "close").reindex(idx).ffill() / vix
    S = pd.DataFrame({s: etf(s).reindex(idx).ffill() for s in SECT})
    f["sectors_above_200d"] = (S > S.rolling(200).mean()).mean(axis=1).where(S.rolling(200).mean().notna().all(axis=1))
    f["sectors_above_50d"] = (S > S.rolling(50).mean()).mean(axis=1).where(S.rolling(50).mean().notna().all(axis=1))
    f["sector_dispersion_1m"] = np.log(S / S.shift(21)).std(axis=1)
    ratio = lambda a, b, h=63: np.log((etf(a).reindex(idx).ffill() / etf(b).reindex(idx).ffill())).diff(h)
    f["cyclical_vs_defensive_XLY_XLP_3m"] = ratio("XLY", "XLP")
    f["tech_vs_utilities_XLK_XLU_3m"] = ratio("XLK", "XLU")
    f["smallcap_vs_spy_IWM_3m"] = ratio("IWM", "SPY")
    f["nasdaq_vs_spy_QQQ_3m"] = ratio("QQQ", "SPY")
    for s, h in (("TLT", 63), ("IEF", 21), ("GLD", 63)):
        f[f"{s}_momentum_{h}d"] = np.log(etf(s).reindex(idx).ffill()).diff(h)
    rs, rb = np.log(spy).diff(), np.log(etf("TLT").reindex(idx).ffill()).diff()
    f["stock_bond_corr_3m"] = rs.rolling(63).corr(rb)
    bil = etf("BIL").reindex(idx).ffill()
    f["tbill_rate"] = np.log(bil).diff(63) * 4
    f["tbill_rate_change_1y"] = f["tbill_rate"] - f["tbill_rate"].shift(252)
    btc = coin("BTC").reindex(idx).ffill()
    f["bitcoin_momentum_21d"] = np.log(btc).diff(21)
    f["month"] = idx.month
    f["presidential_cycle_year"] = idx.year % 4
    mth = idx.to_period("M"); pos = pd.Series(np.arange(len(idx)), index=idx).groupby(mth).rank(method="first")
    cnt = pd.Series(1, index=idx).groupby(mth).transform("size")
    f["turn_of_month"] = ((pos <= 3) | (pos == cnt)).astype(int)
    lc = np.log(spy)
    tg = {"1 week": (lc.shift(-5) - lc, 5), "1 month": (lc.shift(-21) - lc, 21), "3 months": (lc.shift(-63) - lc, 63)}
    return f, tg, spy, ["month", "presidential_cycle_year", "turn_of_month"], pd.Timestamp("2013-01-01")


def crypto_features():
    btc = coin("BTC"); idx = btc.index
    f = pd.DataFrame(index=idx)
    trend_block(btc, f, "", (7, 30, 90, 180, 365), (20, 50, 100, 200))
    A = pd.DataFrame({s: coin(s).reindex(idx) for s in ALTS})
    ma = A.rolling(200, min_periods=200).mean()
    f["alts_above_200d"] = (A > ma).where(ma.notna()).mean(axis=1).where(ma.notna().sum(axis=1) >= 3)
    f["eth_vs_btc_30d"] = np.log(A["ETH"] / btc).diff(30)
    f["alt_dispersion_30d"] = np.log(A / A.shift(30)).std(axis=1)
    spy = etf("SPY").reindex(idx).ffill(); vix = etf("VIX", "close").reindex(idx).ffill()
    f["spy_momentum_21d"] = np.log(spy).diff(30); f["spy_vs_200d_avg"] = np.log(spy / spy.rolling(290).mean())
    f["vix"] = vix; f["vix_change_7d"] = np.log(vix / vix.shift(7))
    f["GLD_momentum_90d"] = np.log(etf("GLD").reindex(idx).ffill()).diff(90)
    f["TLT_momentum_90d"] = np.log(etf("TLT").reindex(idx).ffill()).diff(90)
    bil = etf("BIL").reindex(idx).ffill(); f["tbill_rate"] = np.log(bil).diff(90) * 4
    last_halving = pd.Series([HALVINGS[HALVINGS <= d].max() for d in idx], index=idx)
    f["days_since_halving"] = (idx - pd.DatetimeIndex(last_halving)).days
    f["month"] = idx.month
    f["weekday"] = idx.dayofweek
    lc = np.log(btc)
    tg = {"1 week": (lc.shift(-7) - lc, 7), "1 month": (lc.shift(-30) - lc, 30), "3 months": (lc.shift(-90) - lc, 90)}
    return f, tg, btc, ["month", "weekday"], pd.Timestamp("2023-01-01")


def screen(name, f, tg, buckets, split):
    rows = []
    for hz, (y, step) in tg.items():
        df = f.join(y.rename("y")).dropna(subset=["y"]).iloc[::step]
        for part, m in (("train", df.index < split), ("hold", df.index >= split)):
            x = df[m]
            for col in f.columns:
                if col in buckets:
                    if col == "weekday" and hz != "1 week":
                        continue
                    for b in sorted(x[col].dropna().unique()):
                        a = x.loc[x[col] == b, "y"]; o = x.loc[x[col] != b, "y"]
                        if len(a) < 8:
                            continue
                        t, p = sst.ttest_ind(a, o, equal_var=False)
                        rows.append(dict(market=name, horizon=hz, variable=f"{col}={int(b)}", part=part,
                                         link=a.mean() - o.mean(), t=t, p=p, n=len(a)))
                else:
                    z = x[[col, "y"]].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
                    if len(z) < 20:
                        continue
                    rho, p = sst.spearmanr(z[col], z["y"])
                    rows.append(dict(market=name, horizon=hz, variable=col, part=part, link=rho,
                                     t=rho * np.sqrt((len(z) - 2) / max(1 - rho ** 2, 1e-12)), p=p, n=len(z)))
    return rows


def bh(p, q=0.05):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    ok = p[o] <= q * np.arange(1, n + 1) / n
    k = np.max(np.where(ok)[0]) + 1 if ok.any() else 0
    out = np.zeros(n, bool); out[o[:k]] = True
    return out


def timing(f, y, price, surv, step, split, cost):
    """Long when the survivors' combined signal > 0, else cash; also the 200-day rule and buy-and-hold."""
    df = f.join(y.rename("y")).dropna(subset=["y"]).iloc[::step]
    tr = df.index < split
    zs = []
    for v, s in surv:
        if "=" in v:
            col = v.split("=")[0]; means = df[tr].groupby(col)["y"].mean(); x = df[col].map(means)
        else:
            x = df[v] * s
        zs.append(((x - x[tr].mean()) / x[tr].std()).clip(-3, 3))
    sig = pd.concat(zs, axis=1).mean(axis=1)
    out = {}
    for nm, pos in (("direction signal", (sig > 0).astype(float)),
                    ("200-day rule", (price.reindex(df.index) > price.rolling(200).mean().reindex(df.index)).astype(float)),
                    ("buy and hold", pd.Series(1.0, index=df.index))):
        r = pos * df["y"] - pos.diff().abs().fillna(pos.abs()) * cost
        for part, m in (("train", tr), ("hold", ~tr)):
            x = r[m]; ppy = 252 / step if cost < 0.001 else 365 / step
            out[(nm, part)] = dict(ann_return=x.mean() * ppy, sharpe=x.mean() / x.std() * np.sqrt(ppy) if x.std() > 0 else 0,
                                   time_in_market=pos[m].mean())
    return pd.DataFrame(out).T


def main():
    rows, data = [], {}
    for name, fn in (("SPY", stock_features), ("BTC", crypto_features)):
        f, tg, price, buckets, split = fn()
        data[name] = (f, tg, price, split)
        rows += screen(name, f, tg, buckets, split)
        print(f"{name}: {f.shape[1]} variables", flush=True)
    R = pd.DataFrame(rows)
    T = R[R.part == "train"].copy()
    T["survives"] = bh(T.p.to_numpy())
    H = R[R.part == "hold"].set_index(["market", "horizon", "variable"])[["link", "n"]]
    H.columns = ["hold_link", "hold_n"]
    T = T.join(H, on=["market", "horizon", "variable"])
    T["replicated"] = T.survives & (np.sign(T.link) == np.sign(T.hold_link))
    T.to_csv(os.path.join(OUT, "direction_screen.csv"), index=False)
    pd.set_option("display.width", 220)
    print(f"\ntests: {len(T)}, survive correction: {T.survives.sum()}, same sign on holdout: {T.replicated.sum()}")
    cols = ["market", "horizon", "variable", "link", "t", "n", "hold_link", "hold_n", "replicated"]
    print(T[T.survives].sort_values(["market", "horizon", "p"])[cols].round(3).to_string(index=False))
    print("\nStrongest training links that did NOT survive the correction (top 15 by |t|):")
    print(T[~T.survives].reindex(T[~T.survives].t.abs().sort_values(ascending=False).index)[cols].head(15).round(3).to_string(index=False))
    res = []
    for (mk, hz), g in T[T.survives].groupby(["market", "horizon"]):
        f, tg, price, split = data[mk]
        y, step = tg[hz]
        tb = timing(f, y, price, [(r.variable, np.sign(r.link)) for r in g.itertuples()], step, split,
                    0.0002 if mk == "SPY" else 0.0013)
        tb["market"] = mk; tb["horizon"] = hz; tb["n_vars"] = len(g)
        res.append(tb)
    if res:
        TT = pd.concat(res)
        TT.to_csv(os.path.join(OUT, "direction_timing.csv"))
        print("\nTiming test (long when signal > 0, else cash):")
        print(TT.round(3).to_string())


if __name__ == "__main__":
    main()
