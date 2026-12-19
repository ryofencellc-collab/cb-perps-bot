"""Long/short trend research on Coinbase US meme perps: DOGE (DOG, 5,000 DOGE) and 1k SHIB (SHP, 10M SHIB).

Costs: same as C5 (0.10% fee + 0.03% slippage per fill, 10%/yr funding always paid).
History: Coinbase spot hourly candles from mid-2021 (perps track spot via funding).
Note on holdout: the last 12 months of DOGE/SHIB spot were already seen in scripts/meme_lab.py (long-only, DEX costs),
so the holdout here is NOT clean. Selection uses walk-forward-free fixed rules + robustness; the real test is
forward paper trading.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bot import lab as L  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CS = {"DOGE": 5000.0, "SHIB": 10_000_000.0}
HOLDOUT = pd.Timestamp("2025-12-19 20:00", tz="UTC")
WARMUP = pd.Timedelta(days=220)
DATA = {s: pd.read_csv(os.path.join(ROOT, "data", f"{s}-USD_1h.csv.gz"), index_col=0, parse_dates=True) for s in CS}
BTC = pd.read_csv(os.path.join(ROOT, "data", "BTC-USD_1h.csv.gz"), index_col=0, parse_dates=True)
DAILY = {s: L.daily(df) for s, df in DATA.items()}
BTC_D = L.daily(BTC)
START = max(df.index[0] for df in DATA.values()) + WARMUP

BASES = {
    "tsmom_ens": lambda df, d: L.s_tsmom_ens(df, d),
    "tsmom_fast": lambda df, d: L.s_tsmom_ens(df, d, horizons=(3, 7, 14, 30)),
    "ma_ens": lambda df, d: L.s_ma_ens(df, d),
    "ma_fast": lambda df, d: L.s_ma_ens(df, d, mas=(5, 10, 20, 50, 100)),
    "ewmac_all": lambda df, d: L.s_ewmac(df, d, speed="all"),
    "ewmac_fast": lambda df, d: L.s_ewmac(df, d, speed="fast"),
    "donchian6h_40": lambda df, d: L.s_donchian_6h(df, d, n=40),
    "donchian6h_80": lambda df, d: L.s_donchian_6h(df, d, n=80),
}
BTC_REF = {k: f(BTC, BTC_D) for k, f in BASES.items()}


def signal(base, short_w, btc_agree, sym, stop=None):
    df, d = DATA[sym], DAILY[sym]
    s = BASES[base](df, d)
    if btc_agree:
        s = L.o_agree(s, BTC_REF[base])
    if short_w < 1:
        s = L.o_long_bias(s, short_w)
    if stop:
        s = L.o_atr_stop(df, s, stop)
    return s


def run(cfg, a, b, cost_mult=1.0, eq0=1000.0):
    curves, segs, to = [], [], 0.0
    for sym in CS:
        df = DATA[sym]
        m = (df.index >= a) & (df.index < b)
        sig = signal(cfg["base"], cfg["short"], cfg["btc"], sym, cfg.get("stop"))[m]
        eq, sg, t = L.simulate(df[m], sig, CS[sym], eq0 / len(CS), cost_mult=cost_mult, target_vol=cfg["vol"],
                               band=1.0, decide=L.daily_decide(df.index[m]))
        curves.append(eq)
        segs.append(sg)
        to += t
    idx = curves[0].index.union(curves[1].index)
    eq = sum(c.reindex(idx).ffill().fillna(eq0 / len(CS)) for c in curves)
    return eq, np.concatenate(segs), to


def fold_share(eq, days=182):
    d = eq.resample("1D").last().dropna()
    f = [d.iloc[i:i + days] for i in range(0, len(d), days)]
    f = [c.iloc[-1] / c.iloc[0] - 1 for c in f if len(c) > days // 2]
    return float(np.mean([x > 0 for x in f])), len(f)


def configs():
    for base in BASES:
        for short in (1.0, 0.5, 0.3, 0.0):
            for btc in (False, True):
                for vol in (0.40, 0.60):
                    yield {"base": base, "short": short, "btc": btc, "vol": vol}
    for base in ("tsmom_ens", "ewmac_all", "ma_ens"):
        for short in (1.0, 0.3):
            yield {"base": base, "short": short, "btc": True, "vol": 0.40, "stop": 2.5}


def main():
    rows = []
    for cfg in configs():
        eq, segs, to = run(cfg, START, HOLDOUT)
        m = L.metrics(eq, segs, to)
        m["pos_folds"], m["folds"] = fold_share(eq)
        st, _, _ = run(cfg, START, HOLDOUT, cost_mult=2.0)
        m["ret_2x_cost"] = float(st.iloc[-1] / st.iloc[0] - 1)
        top3 = np.sort(segs)[::-1]
        m["pnl"] = float(segs.sum())
        m["pnl_minus_top3"] = float(top3[3:].sum())
        h, hs, hto = run(cfg, HOLDOUT, DATA["DOGE"].index[-1] + pd.Timedelta(hours=1))
        hm = L.metrics(h, hs, hto)
        rows.append({"label": json.dumps(cfg), **m, "holdout_ret": hm["return"], "holdout_dd": hm["max_drawdown"]})
    t = pd.DataFrame(rows)
    n = len(t)
    t["dsr_n10"] = [L.deflated_sharpe(r.sharpe, 10, t.sharpe.std(), r.days, r.skew, r.kurt) for r in t.itertuples()]
    t["gate"] = ((t.trades >= 60) & (t.profit_factor >= 1.3) & (t.sharpe >= 1.0) & (t.max_drawdown <= 0.30) &
                 (t.pos_folds >= 0.6) & (t.ret_2x_cost > 0))
    t.sort_values("sharpe", ascending=False).to_csv(os.path.join(ROOT, "reports", "meme_perps_trials.csv"), index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_colwidth", 80)
    cols = ["label", "cagr", "sharpe", "max_drawdown", "profit_factor", "trades", "pos_folds", "ret_2x_cost",
            "pnl_minus_top3", "holdout_ret", "holdout_dd", "gate"]
    print("research", START.date(), "->", HOLDOUT.date(), "| trials", n, "| pass gate", int(t.gate.sum()))
    print(t.sort_values("sharpe", ascending=False)[cols].head(25).round(3).to_string(index=False))
    bh = t[t.label.str.contains('"short": 0.0')]
    print("\nby short weight (median sharpe):")
    for sw in ("1.0", "0.5", "0.3", "0.0"):
        sub = t[t.label.str.contains(f'"short": {sw}')]
        print(sw, round(sub.sharpe.median(), 2), "median holdout", round(sub.holdout_ret.median(), 3))
    return t


if __name__ == "__main__":
    main()
