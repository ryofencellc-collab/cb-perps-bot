"""Variable screen: which simple variables predict the next move? See reports/feature_prereg.md."""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sst

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "reports")
SPLIT = pd.Timestamp("2023-01-01", tz="UTC")
CRYPTO = ["BTC", "ETH", "SOL", "XRP", "LTC", "BCH", "LINK", "DOT", "AVAX", "DOGE", "XLM"]
HOURLY_H = [1, 4, 24]
BUCKETS = ["hour", "dow"]


# ------------------------------------------------------------------ data
def load_crypto(sym):
    d = pd.read_csv(os.path.join(ROOT, "data", f"{sym}-USD_1h.csv.gz"))
    d.index = pd.to_datetime(d["time"], utc=True)
    d = d[~d.index.duplicated()].sort_index()
    return d.rename(columns={"open": "o", "high": "h", "low": "l", "close": "c", "volume": "v"})[
        ["o", "h", "l", "c", "v"]]


def load_gold_hourly():
    m1 = gold.load_m1()
    m1.index = pd.DatetimeIndex(m1["utc"]).tz_localize("UTC") if pd.DatetimeIndex(m1["utc"]).tz is None \
        else pd.DatetimeIndex(m1["utc"])
    h = m1[["o", "h", "l", "c"]].resample("1h").agg({"o": "first", "h": "max", "l": "min", "c": "last"})
    h = h.dropna()
    h["v"] = np.nan
    return h


def hourly_features(d, clock_tz="UTC", btc=None):
    f = pd.DataFrame(index=d.index)
    lc = np.log(d["c"])
    r1 = lc.diff()
    vol = r1.rolling(168, min_periods=100).std()
    for k in [1, 4, 24, 72, 168]:
        f[f"past{k}h"] = (lc - lc.shift(k)) / (vol * np.sqrt(k))
    f["volratio"] = r1.rolling(24).std() / vol
    for n in [24, 168]:
        hi = d["h"].rolling(n).max(); lo = d["l"].rolling(n).min()
        f[f"rangepos{n}"] = (d["c"] - lo) / (hi - lo)
        f[f"dist_ma{n}"] = (lc - lc.rolling(n).mean()) / vol
    if d["v"].notna().any():
        f["volume_z"] = np.log(d["v"].rolling(24).mean() / d["v"].rolling(168).mean())
    loc = d.index.tz_convert(clock_tz)
    f["hour"] = loc.hour; f["dow"] = loc.dayofweek
    if btc is not None:
        bl = np.log(btc["c"]).reindex(d.index)
        bv = bl.diff().rolling(168, min_periods=100).std()
        f["btc_past1h"] = bl.diff() / bv
        f["btc_past4h"] = (bl - bl.shift(4)) / (bv * 2)
    tg = {h: lc.shift(-h) - lc for h in HOURLY_H}
    return f, tg, vol


def spy_features():
    rd = lambda s: pd.read_csv(os.path.join(ROOT, "data", f"{s}_1d.csv.gz"), parse_dates=["date"]).set_index("date")
    spy = rd("SPY"); vix = rd("VIX")["close"]; v3 = rd("VIX3M")["close"]; v9 = rd("VIX9D")["close"]
    spy = spy[spy.index >= "2007-01-01"]
    c = spy["adj_close"]; lc = np.log(c)
    f = pd.DataFrame(index=spy.index)
    for k in [1, 5, 20]:
        f[f"past{k}d"] = lc - lc.shift(k)
    dlt = c.diff(); up = dlt.clip(lower=0).ewm(alpha=0.5).mean(); dn = (-dlt.clip(upper=0)).ewm(alpha=0.5).mean()
    f["rsi2"] = 100 - 100 / (1 + up / dn)
    vx = vix.reindex(f.index)
    f["vix_pct"] = vx.rolling(252).apply(lambda w: (w[:-1] < w[-1]).mean(), raw=True)
    f["vix_vix3m"] = vx / v3.reindex(f.index)
    f["vix9d_vix"] = v9.reindex(f.index) / vx
    f["gap"] = np.log(spy["open"] / spy["close"].shift(1))
    f["dist_ma200"] = lc - lc.rolling(200).mean()
    f["dow"] = f.index.dayofweek
    mth = f.index.to_period("M")
    pos = pd.Series(np.arange(len(f)), index=f.index).groupby(mth).rank(method="first")
    cnt = pd.Series(1, index=f.index).groupby(mth).transform("size")
    f["turn_of_month"] = ((pos <= 3) | (pos == cnt)).astype(int)
    tg = {
        "cc": lc.shift(-1) - lc,
        "overnight": np.log(spy["open"].shift(-1) / spy["close"]),
        "intraday": np.log(spy["close"].shift(-1) / spy["open"].shift(-1)),
    }
    f.index = f.index.tz_localize("UTC")
    tg = {k: v.set_axis(f.index) for k, v in tg.items()}
    vol = (lc.diff().rolling(60).std()).set_axis(f.index)
    return f, tg, vol


# ------------------------------------------------------------------ tests
def screen_one(market, f, tg, step_of, buckets):
    rows = []
    for hz, y in tg.items():
        step = step_of(hz)
        df = f.join(y.rename("y")).dropna(subset=["y"])
        df = df.iloc[::step]
        for part, m in [("train", df.index < SPLIT), ("hold", df.index >= SPLIT)]:
            x = df[m]
            for col in f.columns:
                if col in buckets:
                    for b in sorted(x[col].dropna().unique()):
                        a = x.loc[x[col] == b, "y"].dropna(); o = x.loc[x[col] != b, "y"].dropna()
                        if len(a) < 30:
                            continue
                        t, p = sst.ttest_ind(a, o, equal_var=False)
                        rows.append(dict(market=market, horizon=hz, var=f"{col}={int(b)}", part=part,
                                         stat=a.mean() - o.mean(), t=t, p=p, n=len(a)))
                else:
                    z = x[[col, "y"]].replace([np.inf, -np.inf], np.nan).dropna()
                    if len(z) < 100:
                        continue
                    rho, p = sst.spearmanr(z[col], z["y"])
                    t = rho * np.sqrt((len(z) - 2) / max(1 - rho * rho, 1e-12))
                    rows.append(dict(market=market, horizon=hz, var=col, part=part, stat=rho, t=t, p=p, n=len(z)))
    return rows


def bh(p, q=0.05):
    p = np.asarray(p); n = len(p); order = np.argsort(p)
    thresh = q * np.arange(1, n + 1) / n
    passed = p[order] <= thresh
    k = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    out = np.zeros(n, bool); out[order[:k]] = True
    return out


# ------------------------------------------------------------------ strategy from survivors
def build_and_test(market, f, y, vol, survivors, step, cost_side, ppy):
    df = f.join(y.rename("y")).join(vol.rename("vol")).dropna(subset=["y", "vol"]).iloc[::step]
    tr = df.index < SPLIT
    parts = []
    for v, sign in survivors:
        if "=" in v:   # bucket -> training mean of target in that bucket, standardized
            col = v.split("=")[0]
            means = df[tr].groupby(col)["y"].mean()
            x = df[col].map(means)
        else:
            x = df[v] * sign
        mu, sd = x[tr].mean(), x[tr].std()
        parts.append(((x - mu) / sd).clip(-3, 3))
    fc = pd.concat(parts, axis=1).mean(axis=1).fillna(0)
    vmed = df.loc[tr, "vol"].median()
    pos = fc.clip(-1, 1) * (vmed / df["vol"]).clip(upper=2)
    ret = pos * df["y"] - pos.diff().abs().fillna(pos.abs()) * cost_side
    out = {}
    for part, m in [("train", tr), ("hold", ~tr)]:
        r = ret[m]
        out[f"{part}_sharpe"] = r.mean() / r.std() * np.sqrt(ppy) if r.std() > 0 else 0
        out[f"{part}_annret"] = r.mean() * ppy
    by = ret[~tr].groupby(ret[~tr].index.year).sum()
    out["hold_pos_years"] = int((by > 0).sum()); out["hold_years"] = len(by)
    out["turnover_per_yr"] = pos.diff().abs().mean() * ppy
    return out, ret


def main():
    all_rows = []; data = {}
    btc = load_crypto("BTC")
    for s in CRYPTO:
        d = load_crypto(s)
        f, tg, vol = hourly_features(d, "UTC", None if s == "BTC" else btc)
        data[s] = (f, tg, vol, 0.0013, 8760)
        all_rows += screen_one(s, f, tg, lambda h: h, BUCKETS)
        print("screened", s, flush=True)
    gd = load_gold_hourly()
    f, tg, vol = hourly_features(gd, gold.ET)
    gold_cost = (0.225 / gd["c"]).reindex(f.index)
    data["GOLD"] = (f, tg, vol, float(gold_cost.median()), 5980)
    all_rows += screen_one("GOLD", f, tg, lambda h: h, BUCKETS)
    print("screened GOLD", flush=True)
    f, tg, vol = spy_features()
    data["SPY"] = (f, tg, vol, 0.0002, 252)
    all_rows += screen_one("SPY", f, tg, lambda h: 1, ["dow", "turn_of_month"])
    print("screened SPY", flush=True)

    res = pd.DataFrame(all_rows)
    trn = res[res.part == "train"].copy()
    trn["bh_pass"] = bh(trn["p"].to_numpy())
    hold = res[res.part == "hold"].set_index(["market", "horizon", "var"])[["stat", "t", "n"]]
    hold.columns = ["hold_stat", "hold_t", "hold_n"]
    trn = trn.join(hold, on=["market", "horizon", "var"])
    trn["replicated"] = trn["bh_pass"] & (np.sign(trn["stat"]) == np.sign(trn["hold_stat"]))
    trn.to_csv(os.path.join(OUT, "feature_screen.csv"), index=False)
    print(f"\ntests: {len(trn):,}  survived FDR: {trn.bh_pass.sum()}  same sign on holdout: {trn.replicated.sum()}")

    strat = []
    for (mk, hz), g in trn[trn.bh_pass].groupby(["market", "horizon"]):
        f, tg, vol, cost, ppy_base = data[mk]
        step = hz if isinstance(hz, (int, np.integer)) else 1
        ppy = ppy_base / step
        surv = [(r.var, np.sign(r.stat)) for r in g.itertuples()]
        o, _ = build_and_test(mk, f, tg[hz], vol, surv, step, cost, ppy)
        strat.append(dict(market=mk, horizon=hz, n_vars=len(surv), vars=";".join(v for v, _ in surv), **o,
                          passed=o["hold_sharpe"] > 0.5 and o["hold_pos_years"] >= 3))
    st = pd.DataFrame(strat).sort_values("hold_sharpe", ascending=False)
    st.to_csv(os.path.join(OUT, "feature_strategies.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    print(st.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
