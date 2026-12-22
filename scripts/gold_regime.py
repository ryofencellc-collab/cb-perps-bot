"""Regime switches on all 8,640 gold IFVG variants. See reports/gold_regime_prereg.md."""
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold  # noqa: E402
from scripts import gold_lab as G  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "reports")
TRAIN_END = np.datetime64("2023-01-01")


def switches(tr):
    """Return {name: boolean mask} using only information known before each trade."""
    R = pd.Series(tr["R"].to_numpy())
    m = {"none": np.ones(len(R), bool)}
    for n in [10, 20, 40, 60, 100]:
        past_sum = R.rolling(n).sum().shift(1)
        past_win = (R > 0).astype(float).rolling(n).mean().shift(1)
        m[f"perf{n}_sum>0"] = (past_sum > 0).to_numpy()
        m[f"perf{n}_win>50"] = (past_win > 0.50).to_numpy()
        m[f"perf{n}_win>55"] = (past_win > 0.55).to_numpy()
    for col, tag in [("volrank", "vol"), ("trendrank", "trendstr")]:
        x = tr[col].to_numpy()
        m[f"{tag}>50"] = x > 0.50
        m[f"{tag}>67"] = x > 0.67
        m[f"{tag}<33"] = x < 0.33
    return m


def quick(R, years):
    n = len(R)
    if n < 3:
        return dict(n=n, avgR=np.nan, t=np.nan, pf=np.nan, win=np.nan, posyrs=np.nan)
    sd = R.std(ddof=1)
    w = R[R > 0].sum(); l = -R[R < 0].sum()
    by = pd.Series(R).groupby(years).sum()
    return dict(n=n, avgR=R.mean(), t=R.mean() / sd * np.sqrt(n) if sd > 0 else 0,
                pf=w / l if l > 0 else np.inf, win=(R > 0).mean(), posyrs=(by > 0).sum())


def main():
    t0 = time.time()
    lab = gold.Lab(gold.load_m1())
    grid = list(itertools.product(G.SESSIONS, G.TFS, G.STOPS, G.WINDOWS, G.TRENDS, G.RRS, G.BES, G.MINRISK))
    rows = []
    for k, (ss, tf, st, w, tm, rr, be, mr) in enumerate(grid):
        cfg = dict(session=ss, tf=tf, stop=st, window=w, trend=tm, rr=rr, be=be, minrisk=mr)
        tr = G.run_one(lab, cfg)
        if len(tr) < 50:
            continue
        et = tr["entry_time"].to_numpy()
        is_tr = et < TRAIN_END
        yrs = pd.DatetimeIndex(et).year.to_numpy()
        R = tr["R"].to_numpy()
        for name, mask in switches(tr).items():
            a = mask & is_tr; b = mask & ~is_tr
            qa = quick(R[a], yrs[a]); qb = quick(R[b], yrs[b])
            rows.append({"variant": k, **cfg, "switch": name,
                         **{f"tr_{x}": y for x, y in qa.items()}, **{f"ho_{x}": y for x, y in qb.items()}})
        if k % 1000 == 0:
            print(f"{k}/{len(grid)} {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "gold_regime_all.csv.gz"), index=False, compression="gzip")
    print(f"{len(df):,} combinations in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
