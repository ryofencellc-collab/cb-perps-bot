"""Non-price variables vs market direction: economy, credit, rates, valuation, crypto sentiment/positioning.

Every series is shifted by its publication lag, so a value is used only after the public could see it.
Targets: SPY next 1 / 3 / 12 months; BTC next 1 / 3 months. Samples taken monthly; t-stats use an effective
sample size (n x 21 / horizon days) for overlapping windows. Train: stocks 1994-2012, crypto 2018-2022.
Holdout: stocks 2013-2026, crypto 2023-2026. Benjamini-Hochberg 5% across all tests, then same sign on
holdout. Survivors -> combined signal -> timing test where cash earns the T-bill rate (BIL).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sst

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.direction import bh, coin, etf  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
MAC = os.path.join(ROOT, "data", "macro")
OUT = os.path.join(ROOT, "reports")
# publication lag in calendar days (conservative)
LAG = {"T10Y2Y": 1, "T10Y3M": 1, "BAA10Y": 1, "AAA10Y": 1, "DGS10": 1, "DGS2": 1, "DFF": 1, "T5YIE": 1,
       "DTWEXBGS": 1, "VIXCLS": 1, "NFCI": 6, "ANFCI": 6, "STLFSI4": 8, "ICSA": 6, "WALCL": 2,
       "SAHMREALTIME": 40, "UNRATE": 40, "M2SL": 60, "UMCSENT": 31}


def fred(s, idx):
    d = pd.read_csv(os.path.join(MAC, f"fred_{s}.csv"))
    d.columns = ["date", "v"]
    d["date"] = pd.to_datetime(d["date"]) + pd.Timedelta(days=LAG[s])
    d["v"] = pd.to_numeric(d["v"], errors="coerce")
    x = d.dropna().set_index("date")["v"]
    x = x[~x.index.duplicated(keep="last")]
    return x.reindex(x.index.union(idx)).ffill().reindex(idx)


def cape(idx, spy):
    x = pd.read_excel(os.path.join(MAC, "shiller_ie_data.xls"), sheet_name="Data", header=7)
    x = x[pd.to_numeric(x["Date"], errors="coerce").notna()]
    yr = x["Date"].astype(float)
    dates = pd.to_datetime([f"{int(y)}-{int(round((y % 1) * 100)):02d}-01" for y in yr])
    c = pd.Series(pd.to_numeric(x["CAPE"], errors="coerce").to_numpy(), index=dates).dropna()
    c.index = c.index + pd.offsets.MonthEnd(0) + pd.Timedelta(days=90)     # earnings arrive ~3 months late
    c = c.reindex(c.index.union(idx)).ffill().reindex(idx)
    last = c.last_valid_index()
    ext = c[last] * spy / spy[last]                                         # extend past file end with price
    return c.where(c.index <= last, ext)


def common_macro(idx, spy):
    f = pd.DataFrame(index=idx)
    g = {s: fred(s, idx) for s in LAG}
    f["yield_curve_10y_2y"] = g["T10Y2Y"]; f["yield_curve_10y_3m"] = g["T10Y3M"]
    f["yield_curve_change_3m"] = g["T10Y3M"] - g["T10Y3M"].shift(63)
    f["credit_spread_baa"] = g["BAA10Y"]; f["credit_spread_aaa"] = g["AAA10Y"]
    f["credit_spread_change_3m"] = g["BAA10Y"] - g["BAA10Y"].shift(63)
    f["credit_spread_change_1m"] = g["BAA10Y"] - g["BAA10Y"].shift(21)
    f["financial_conditions_nfci"] = g["NFCI"]; f["financial_conditions_change_1m"] = g["NFCI"] - g["NFCI"].shift(21)
    f["adjusted_fin_conditions_anfci"] = g["ANFCI"]; f["financial_stress_stlfsi"] = g["STLFSI4"]
    claims = g["ICSA"].rolling(20).mean()
    f["jobless_claims_yoy"] = np.log(claims / claims.shift(252))
    f["jobless_claims_vs_1y_low"] = claims / claims.rolling(252).min() - 1
    f["sahm_recession_signal"] = g["SAHMREALTIME"]
    f["unemployment_change_1y"] = g["UNRATE"] - g["UNRATE"].shift(252)
    f["fed_funds_change_6m"] = g["DFF"] - g["DFF"].shift(126)
    f["fed_funds_change_1y"] = g["DFF"] - g["DFF"].shift(252)
    f["ten_year_yield"] = g["DGS10"]; f["ten_year_change_3m"] = g["DGS10"] - g["DGS10"].shift(63)
    f["real_yield_10y"] = g["DGS10"] - g["T5YIE"]
    f["inflation_expectations_5y"] = g["T5YIE"]
    f["dollar_change_3m"] = np.log(g["DTWEXBGS"] / g["DTWEXBGS"].shift(63))
    f["fed_balance_sheet_change_6m"] = np.log(g["WALCL"] / g["WALCL"].shift(126))
    f["m2_growth_1y"] = np.log(g["M2SL"] / g["M2SL"].shift(252))
    f["consumer_sentiment"] = g["UMCSENT"]; f["consumer_sentiment_change_1y"] = g["UMCSENT"] - g["UMCSENT"].shift(252)
    cp = cape(idx, spy)
    f["cape_valuation"] = cp
    f["cape_vs_its_10y_history"] = cp.rolling(2520, min_periods=1260).apply(lambda w: (w[:-1] < w[-1]).mean(), raw=True)
    f["earnings_yield_minus_10y"] = 1 / cp - g["DGS10"] / 100
    return f


def screen(name, f, targets, split):
    rows = []
    for hz, (y, days) in targets.items():
        df = f.join(y.rename("y")).dropna(subset=["y"]).iloc[::21]
        for part, m in (("train", df.index < split), ("hold", df.index >= split)):
            x = df[m]
            for col in f.columns:
                z = x[[col, "y"]].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
                if len(z) < 24:
                    continue
                rho = sst.spearmanr(z[col], z["y"])[0]
                neff = max(len(z) * 21 / days, 3)
                t = rho * np.sqrt((neff - 2) / max(1 - rho ** 2, 1e-12))
                rows.append(dict(market=name, horizon=hz, variable=col, part=part, link=rho, t=t,
                                 p=2 * sst.t.sf(abs(t), max(neff - 2, 1)), n=len(z), n_eff=round(neff, 1)))
    return rows


def timing(f, y, days, price, cash, surv, split):
    df = f.join(y.rename("y")).dropna(subset=["y"]).iloc[::days]
    cr = np.log(cash).shift(-days) - np.log(cash)
    tr = df.index < split
    zs = [((df[v] * s - (df[v] * s)[tr].mean()) / (df[v] * s)[tr].std()).clip(-3, 3) for v, s in surv]
    sig = pd.concat(zs, axis=1).mean(axis=1)
    c = cr.reindex(df.index).fillna(0)
    out = {}
    rules = {"macro signal": (sig > 0).astype(float),
             "200-day rule": (price.reindex(df.index) > price.rolling(200).mean().reindex(df.index)).astype(float),
             "buy and hold": pd.Series(1.0, index=df.index)}
    for nm, pos in rules.items():
        r = pos * df["y"] + (1 - pos) * c - pos.diff().abs().fillna(0) * 0.0004
        for part, m in (("train", tr), ("hold", ~tr)):
            x = r[m]; ppy = 365 / days * (252 / 365 if price.index.dayofweek.max() < 5 else 1)
            ppy = 252 / days if price.index.dayofweek.max() < 5 else 365 / days
            out[(nm, part)] = dict(ann_return=x.mean() * ppy, sharpe=(x - c[m]).mean() / x.std() * np.sqrt(ppy),
                                   time_in_market=pos[m].mean(), periods=len(x))
    return pd.DataFrame(out).T


def main():
    spy = etf("SPY"); idx = spy.index
    fS = common_macro(idx, spy)
    lc = np.log(spy)
    tS = {"1 month": (lc.shift(-21) - lc, 21), "3 months": (lc.shift(-63) - lc, 63), "12 months": (lc.shift(-252) - lc, 252)}
    btc = coin("BTC"); bidx = btc.index
    fB = common_macro(bidx, spy.reindex(bidx).ffill())
    fg = pd.read_csv(os.path.join(MAC, "fear_greed.csv"))
    fg.index = pd.to_datetime(fg["timestamp"], unit="s") + pd.Timedelta(days=1)
    fg = fg["value"].astype(float).sort_index()
    fB["fear_greed"] = fg.reindex(bidx).ffill(limit=3)
    fB["fear_greed_change_7d"] = fB["fear_greed"] - fB["fear_greed"].shift(7)
    fB["fear_greed_30d_avg"] = fB["fear_greed"].rolling(30).mean()
    fund = glob.glob(os.path.join(MAC, "*funding.csv"))
    if fund:
        d = pd.read_csv(fund[0]); col = [c for c in d.columns if c != "timestamp"][0]
        ts = pd.to_datetime(d["timestamp"], unit="ms", errors="coerce")
        if ts.isna().all():
            ts = pd.to_datetime(d["timestamp"], errors="coerce").dt.tz_localize(None)
        s = pd.Series(d[col].astype(float).to_numpy(), index=ts).sort_index()
        daily = s.resample("1D").mean().shift(1)
        fB["funding_rate_7d"] = daily.rolling(7).mean().reindex(bidx)
        fB["funding_rate_30d"] = daily.rolling(30).mean().reindex(bidx)
    lb = np.log(btc)
    tB = {"1 month": (lb.shift(-30) - lb, 30), "3 months": (lb.shift(-90) - lb, 90)}
    sS, sB = pd.Timestamp("2013-01-01"), pd.Timestamp("2023-01-01")
    R = pd.DataFrame(screen("SPY", fS, tS, sS) + screen("BTC", fB, tB, sB))
    T = R[R.part == "train"].copy(); T["survives"] = bh(T.p.to_numpy())
    H = R[R.part == "hold"].set_index(["market", "horizon", "variable"])[["link", "n"]]
    H.columns = ["hold_link", "hold_n"]
    T = T.join(H, on=["market", "horizon", "variable"])
    T["replicated"] = T.survives & (np.sign(T.link) == np.sign(T.hold_link))
    T.to_csv(os.path.join(OUT, "direction_macro_screen.csv"), index=False)
    pd.set_option("display.width", 230)
    cols = ["market", "horizon", "variable", "link", "t", "n_eff", "hold_link", "hold_n", "survives", "replicated"]
    print(f"variables: SPY {fS.shape[1]}, BTC {fB.shape[1]}; tests {len(T)}; survive {T.survives.sum()}; replicate {T.replicated.sum()}")
    print("\nTop 25 by training |t|:")
    print(T.reindex(T.t.abs().sort_values(ascending=False).index)[cols].head(25).round(3).to_string(index=False))
    cash = etf("BIL")
    res = []
    for mk, f, tg, price, split in (("SPY", fS, tS, spy, sS), ("BTC", fB, tB, btc, sB)):
        for hz, (y, days) in tg.items():
            g = T[(T.market == mk) & (T.horizon == hz)]
            pick = g[g.survives] if g.survives.any() else g.reindex(g.t.abs().sort_values(ascending=False).index).head(5)
            tb = timing(f, y, days, price, cash.reindex(price.index).ffill(), [(r.variable, np.sign(r.link)) for r in pick.itertuples()], split)
            tb["market"] = mk; tb["horizon"] = hz; tb["picked_by"] = "survivors" if g.survives.any() else "top 5 training"
            tb["vars"] = ", ".join(pick.variable); res.append(tb)
    TT = pd.concat(res); TT.to_csv(os.path.join(OUT, "direction_macro_timing.csv"))
    x = TT.reset_index().rename(columns={"level_0": "rule", "level_1": "period"})
    pd.set_option("display.max_colwidth", 120)
    print("\nTiming on holdout (cash earns T-bills; Sharpe is versus T-bills):")
    print(x[x.period == "hold"].drop(columns="period").round(3).to_string(index=False))
    print("\nTraining period:")
    print(x[x.period == "train"].drop(columns=["period", "vars"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
