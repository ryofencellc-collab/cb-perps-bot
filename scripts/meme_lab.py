"""Backtest long-only trend rules on established meme coins (Coinbase hourly history).

Caveats baked into the report:
- Survivorship: only coins that lived long enough to be listed on Coinbase are here.
- Costs modeled as a DEX swap: 0.30% pool/route fee + 0.20% slippage per side, no funding (spot).
- Research period ends 2025-12-19; the last 12 months are reported separately as a holdout.
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bot import config as C  # noqa: E402
from bot import lab as L  # noqa: E402

C.FEE_PER_SIDE, C.SLIPPAGE_PER_SIDE, C.FUNDING_APR = 0.0030, 0.0020, 0.0
MEMES = ["DOGE", "SHIB", "PEPE", "BONK", "WIF", "FLOKI", "POPCAT", "MOG", "PENGU", "TRUMP", "FARTCOIN", "MEW",
         "PNUT", "TURBO"]
HOLDOUT = pd.Timestamp("2025-12-19 20:00", tz="UTC")
WARMUP = pd.Timedelta(days=200)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STRATS = {
    "hold": lambda df, d: pd.Series(1.0, index=df.index),
    "tsmom_ens": lambda df, d: L.s_tsmom_ens(df, d).clip(lower=0),
    "tsmom_ens_fast": lambda df, d: L.s_tsmom_ens(df, d, horizons=(3, 7, 14, 30)).clip(lower=0),
    "ma_ens": lambda df, d: L.s_ma_ens(df, d, mas=(10, 20, 50, 100)).clip(lower=0),
    "ewmac_all": lambda df, d: L.s_ewmac(df, d, speed="all").clip(lower=0),
    "ewmac_fast": lambda df, d: L.s_ewmac(df, d, speed="fast").clip(lower=0),
    "donchian6h_40": lambda df, d: L.s_donchian_6h(df, d, n=40).clip(lower=0),
    "tsmom_7d": lambda df, d: L.s_tsmom(df, d, 7).clip(lower=0),
}


def coin_runs(sym, df, vol):
    d = L.daily(df)
    start = df.index[0] + WARMUP
    out = {}
    for name, fn in STRATS.items():
        sig = fn(df, d)
        cs = 1.0 / float(df.close.median())  # ~$1 "contracts": near-continuous spot sizing
        res = {}
        for per, (a, b) in {"research": (start, HOLDOUT), "holdout": (max(start, HOLDOUT), df.index[-1])}.items():
            m = (df.index >= a) & (df.index <= b)
            if m.sum() < 24 * 60:
                continue
            eq, segs, to = L.simulate(df[m], sig[m], cs, 1000.0, target_vol=vol, max_lev=1.0,
                                      band=0.25, decide=L.daily_decide(df.index[m]))
            res[per] = (eq, segs, to)
        out[name] = res
    return out


def fragility(segs, k=3):
    """Total PnL with the best k trades removed (the 'top-N removal' check)."""
    s = np.sort(segs)[::-1]
    return float(s[k:].sum())


def main(vol=0.6):
    rows, daily = [], {}
    for sym in MEMES:
        f = os.path.join(ROOT, "data", f"{sym}-USD_1h.csv.gz")
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f, index_col=0, parse_dates=True)
        if len(df) < 24 * 300:
            continue
        for name, res in coin_runs(sym, df, vol).items():
            for per, (eq, segs, to) in res.items():
                m = L.metrics(eq, segs, to)
                rows.append({"coin": sym, "strategy": name, "period": per, "start": eq.index[0].date(),
                             "return": m["return"], "cagr": m["cagr"], "sharpe": m["sharpe"],
                             "max_dd": m["max_drawdown"], "trades": m["trades"], "pf": m["profit_factor"],
                             "pnl_minus_top3": fragility(segs) if len(segs) > 3 else np.nan})
                daily[(sym, name, per)] = eq.resample("1D").last().pct_change()
    t = pd.DataFrame(rows)
    # equal-weight portfolio across whichever coins are live each day
    port = []
    for name in STRATS:
        for per in ("research", "holdout"):
            cols = [v for (s, n, p), v in daily.items() if n == name and p == per]
            if not cols:
                continue
            r = pd.concat(cols, axis=1).mean(axis=1).dropna()
            eq = (1 + r).cumprod()
            yrs = max(len(r) / 365, 1e-9)
            port.append({"strategy": name, "period": per, "coins": len(cols),
                         "cagr": eq.iloc[-1] ** (1 / yrs) - 1, "sharpe": r.mean() / r.std() * np.sqrt(365),
                         "max_dd": float((1 - eq / eq.cummax()).max()), "total": eq.iloc[-1] - 1})
    p = pd.DataFrame(port)
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    t.to_csv(os.path.join(ROOT, "reports", "meme_lab_coins.csv"), index=False)
    p.to_csv(os.path.join(ROOT, "reports", "meme_lab_portfolio.csv"), index=False)
    pd.set_option("display.width", 220)
    print(p.round(3).to_string(index=False))
    print()
    print(t[t.period == "research"].pivot_table(index="coin", columns="strategy", values="sharpe").round(2).to_string())
    return t, p


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.6)
