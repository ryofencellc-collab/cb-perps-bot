"""Gold IFVG lab: baseline replica of the Reddit strategy + 2,880 variations.

Selection uses training years only (2015-2022). Holdout 2023+ is reported for the fixed baseline,
and later for the one Frankenstein chosen from training. See reports/gold_prereg.md.
"""
import itertools
import math
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold  # noqa: E402
from bot.lab import _norm_cdf, _norm_ppf  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "reports")
TRAIN_END = pd.Timestamp("2023-01-01")

SESSIONS = {"18:00": 1080, "20:00": 1200, "03:00": 180, "08:20": 500, "09:30": 570}
TFS = [5, 15, 30]
STOPS = {0: "body", 1: "wick", 2: "gap_edge", 3: "atr"}
WINDOWS = [180, 540]
TRENDS = {0: "both", 1: "with_trend"}
RRS = [0.75, 1.0, 1.5, 2.0]
BES = [0.0, 0.5, 0.68]
MINRISK = [0.0, 10.0, 20.0]  # min stop size, basis points of price (amendment after baseline)

BASELINE = dict(session="18:00", tf=15, stop=0, window=540, trend=0, rr=1.0, be=0.0, minrisk=0.0)
OLD_RULE = dict(BASELINE, be=0.68)


def per_trade_dsr(R, n_trials, sr_std):
    """Deflated Sharpe on per-trade returns (Bailey & Lopez de Prado)."""
    if len(R) < 30 or n_trials < 2:
        return float("nan")
    sr = R.mean() / R.std(ddof=1)
    g = 0.5772156649
    sr0 = sr_std * ((1 - g) * _norm_ppf(1 - 1 / n_trials) + g * _norm_ppf(1 - 1 / (n_trials * math.e)))
    sk = pd.Series(R).skew(); ku = pd.Series(R).kurt() + 3
    den = math.sqrt(max(1 - sk * sr + (ku - 1) / 4 * sr * sr, 1e-9))
    return _norm_cdf((sr - sr0) * math.sqrt(len(R) - 1) / den)


def split(tr):
    t = pd.DatetimeIndex(tr["entry_time"])
    return tr[t < TRAIN_END], tr[t >= TRAIN_END]


def run_one(lab, cfg):
    sig = lab.signals(SESSIONS[cfg["session"]], cfg["tf"], cfg["window"], cfg["stop"])
    return lab.run(sig, cfg["rr"], cfg["be"], cfg["trend"], cfg.get("hold", 0), cfg.get("minrisk", 0.0))


def main():
    t0 = time.time()
    m1 = gold.load_m1()
    print(f"loaded {len(m1):,} minutes {m1['et'].iloc[0]} -> {m1['et'].iloc[-1]} ({time.time()-t0:.0f}s)")
    lab = gold.Lab(m1)

    # 1) baseline replica on every year (fixed in advance, no selection)
    base = run_one(lab, BASELINE)
    base.to_csv(os.path.join(OUT, "gold_baseline_trades.csv"), index=False)
    old = run_one(lab, OLD_RULE)
    rows = []
    for name, tr in [("baseline", base), ("old_breakeven_rule", old)]:
        tr_, ho = split(tr)
        for part, x in [("all", tr), ("train", tr_), ("holdout", ho)]:
            rows.append({"name": name, "part": part, **gold.stats(x)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "gold_baseline_summary.csv"), index=False)
    by_year = base.groupby(pd.DatetimeIndex(base["entry_time"]).year)["R"].agg(["count", "mean", "sum",
                                                                                 lambda r: (r > 0).mean()])
    by_year.columns = ["trades", "avgR", "totR", "win"]
    by_year.to_csv(os.path.join(OUT, "gold_baseline_by_year.csv"))
    print(pd.DataFrame(rows).round(3).to_string())
    print(by_year.round(3).to_string())

    # 2) 2,880 variations: stats on training years
    res = []
    grid = list(itertools.product(SESSIONS, TFS, STOPS, WINDOWS, TRENDS, RRS, BES, MINRISK))
    for k, (ss, tf, st, w, tm, rr, be, mr) in enumerate(grid):
        cfg = dict(session=ss, tf=tf, stop=st, window=w, trend=tm, rr=rr, be=be, minrisk=mr)
        tr = run_one(lab, cfg)
        tr_, ho = split(tr)
        a = gold.stats(tr_)
        b = gold.stats(ho)
        res.append({**cfg, **{f"tr_{x}": y for x, y in a.items()}, **{f"ho_{x}": y for x, y in b.items()}})
        if k % 1000 == 0:
            print(f"{k}/{len(grid)} {time.time()-t0:.0f}s")
    df = pd.DataFrame(res)
    df["stop"] = df["stop"].map(STOPS); df["trend"] = df["trend"].map(TRENDS)
    # deflated Sharpe of the best training variant
    srs = (df["tr_avgR"] / (df["tr_avgR"] / df["tr_t"] * np.sqrt(df["tr_trades"]))).replace([np.inf, -np.inf], np.nan)
    df["tr_sr_trade"] = srs
    df.to_csv(os.path.join(OUT, "gold_variants.csv"), index=False)
    print(f"done {len(df)} variants in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
