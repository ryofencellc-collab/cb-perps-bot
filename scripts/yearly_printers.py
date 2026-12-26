"""Year-by-year money printers (hindsight, descriptive) and the market variables behind them.

For each calendar year: the top 3 strategies by that year's Sharpe across all markets of a class
(stocks: 15 ETFs since 1993; crypto: 10 coins since 2017), from the ~30k-strategy universe, costs included.
For each year, market variables for the class benchmark (SPY / BTC):
  known on Jan 1  : prior-year return, above/below 200-day average, prior-year volatility, VIX at start
  only afterwards : the year's return, volatility, max drawdown, % days above 200-day average,
                    daily-return autocorrelation, efficiency ratio (net move / total path)
Then: which variables line up with which kind of winner (trend vs mean-reversion, long vs short).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts import million as M  # noqa: E402
from scripts.rotation import STOCKS, describe, monthly_kernel, sharpe_rows, family  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "reports")
TREND = {"mom", "ma", "x", "don", "near_high", "up"}
REVERT = {"rsi", "bb", "down"}


def style(f1, s1, f2, s2):
    def one(f, s):
        if not f:
            return None
        if f in TREND:
            return "trend" if s > 0 else "reversion"
        if f in REVERT:
            return "reversion" if s > 0 else "trend"
        return "calendar/vol"
    a, b = one(f1, s1), one(f2, s2)
    if b is None or a == b:
        return a
    if "calendar/vol" in (a, b):
        return a if b == "calendar/vol" else b
    return "mixed"


def text(d, mk):
    s = f"{d.sig1}{'' if d.flip1 > 0 else ' (flipped)'}"
    if d.sig2:
        s += f" + {d.sig2}{'' if d.flip2 > 0 else ' (flipped)'}"
    return f"{mk}: {s}, {d['mode']}, hold {d.hold}d"


def market_vars(c, vix=None):
    r = c.pct_change()
    ma200 = c.rolling(200).mean()
    rows = []
    for y in sorted(set(c.index.year))[1:]:
        cy = c[c.index.year == y]
        if len(cy) < 150:
            continue
        prev = c[c.index.year == y - 1]
        ry = r[r.index.year == y].dropna()
        eq = cy / cy.iloc[0]
        row = dict(year=y,
                   prior_year_return=prev.iloc[-1] / prev.iloc[0] - 1 if len(prev) > 100 else np.nan,
                   start_above_200d=bool(prev.iloc[-1] > ma200[prev.index[-1]]) if len(prev) else np.nan,
                   prior_year_vol=r[r.index.year == y - 1].std() * np.sqrt(len(ry)),
                   year_return=cy.iloc[-1] / prev.iloc[-1] - 1 if len(prev) else cy.iloc[-1] / cy.iloc[0] - 1,
                   year_vol=ry.std() * np.sqrt(len(ry)),
                   max_drawdown=(1 - eq / eq.cummax()).max(),
                   pct_days_above_200d=(cy > ma200[cy.index]).mean(),
                   autocorr=ry.autocorr(1),
                   efficiency=abs(np.log(cy.iloc[-1] / cy.iloc[0])) / np.log(cy).diff().abs().sum())
        if vix is not None:
            v = vix[vix.index.year == y]
            row["vix_start"] = vix[vix.index < cy.index[0]].iloc[-1] if (vix.index < cy.index[0]).any() else np.nan
            row["vix_avg"] = v.mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("year")


def main():
    mk = M.load_markets(); mk.pop("GOLD", None)
    for s in STOCKS:
        d = pd.read_csv(os.path.join(ROOT, "data", f"{s}_1d.csv.gz"), parse_dates=["date"]).set_index("date")
        mk[s] = (d["adj_close"], 0.0002, 252)
    best = []
    desc = None
    for name, (c, cost, ann) in mk.items():
        cls = "crypto" if name in M.COINS else "stocks"
        c = c.dropna(); B = M.base_signals(c)
        ret = c.pct_change().fillna(0).to_numpy()
        per = c.index.to_period("M"); months = per.unique()
        month = np.searchsorted(months.asi8, per.asi8).astype(np.int64)
        X = monthly_kernel(B.to_numpy().T.copy(), ret, month, len(months), cost, M.HOLDS)
        if desc is None:
            desc = describe(B.shape[1], list(B.columns), M.HOLDS)
        v = ~desc["invalid"].to_numpy(); X = X[v]; D = desc[v].reset_index(drop=True)
        years = np.array([m.year for m in months])
        for y in np.unique(years):
            m = years == y
            if m.sum() < 12:
                continue
            Xy = X[:, m]
            act = (np.abs(Xy) > 0).sum(axis=1) >= 6
            sh = np.where(act, sharpe_rows(Xy), -np.inf)
            top = np.argsort(-sh)[:5]
            bh = (1 + pd.Series(ret, index=c.index)[c.index.year == y]).prod() - 1
            for rank, i in enumerate(top):
                d = D.iloc[i]
                best.append(dict(cls=cls, year=y, market=name, strategy=text(d, name),
                                 style=style(family(d.sig1), d.flip1, family(d.sig2), d.flip2),
                                 direction=d["mode"], hold=d.hold, ret=float(Xy[i].sum()), sharpe=float(sh[i]),
                                 market_buy_hold=bh))
    Bd = pd.DataFrame(best)
    top3 = (Bd.sort_values("sharpe", ascending=False).groupby(["cls", "year"]).head(3)
              .sort_values(["cls", "year", "sharpe"], ascending=[True, True, False]))
    # market variables
    rd = lambda s: pd.read_csv(os.path.join(ROOT, "data", f"{s}_1d.csv.gz"), parse_dates=["date"]).set_index("date")
    spy = rd("SPY")["adj_close"]; vix = rd("VIX")["close"]
    btc = mk["BTC"][0]
    V = {"stocks": market_vars(spy, vix), "crypto": market_vars(btc)}
    # winner profile per year (top 50 across class) for dissection
    prof = (Bd.sort_values("sharpe", ascending=False).groupby(["cls", "year"]).head(50)
              .groupby(["cls", "year"]).agg(share_trend=("style", lambda s: (s == "trend").mean()),
                                            share_reversion=("style", lambda s: (s == "reversion").mean()),
                                            share_long=("direction", lambda s: (s == "long").mean()),
                                            share_short=("direction", lambda s: (s == "short").mean())))
    out = {}
    for cls in ("stocks", "crypto"):
        t = top3[top3.cls == cls].copy()
        t["rank"] = t.groupby("year").cumcount() + 1
        wide = t[t["rank"] == 1].set_index("year")[["strategy", "style", "direction", "ret", "sharpe", "market_buy_hold"]]
        wide.columns = ["#1 money printer", "#1 style", "#1 direction", "#1 return", "#1 Sharpe", "its market buy-hold"]
        for k in (2, 3):
            wide[f"#{k}"] = t[t["rank"] == k].set_index("year")["strategy"]
        tab = V[cls].join(prof.loc[cls]).join(wide, how="inner")
        out[cls] = tab
        tab.to_csv(os.path.join(OUT, f"printers_{cls}.csv"))
    # dissection: correlations of winner profile with variables
    dis = []
    for cls, tab in out.items():
        for var in [c for c in V[cls].columns]:
            x = tab[var].astype(float)
            for tgt in ("share_trend", "share_reversion", "share_long", "share_short"):
                ok = x.notna() & tab[tgt].notna()
                if ok.sum() >= 6:
                    dis.append(dict(cls=cls, variable=var, winner_trait=tgt,
                                    corr=np.corrcoef(x[ok], tab[tgt][ok])[0, 1], years=int(ok.sum()),
                                    known_on_jan1=var in ("prior_year_return", "start_above_200d",
                                                          "prior_year_vol", "vix_start")))
    Dz = pd.DataFrame(dis)
    Dz.to_csv(os.path.join(OUT, "printers_dissection.csv"), index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 70)
    for cls, tab in out.items():
        print(f"\n===== {cls.upper()} =====")
        print(tab[["year_return", "year_vol", "max_drawdown", "pct_days_above_200d", "autocorr", "efficiency",
                   "share_trend", "share_long", "share_short", "#1 money printer", "#1 return"]].round(2).to_string())
    print("\n===== strongest links (|corr| >= 0.4) =====")
    print(Dz[Dz["corr"].abs() >= 0.4].sort_values(["cls", "corr"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
