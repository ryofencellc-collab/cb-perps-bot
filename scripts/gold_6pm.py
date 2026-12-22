"""The 6pm-ET gold long, year by year: buy at the 18:00 reopen, stop 1x 14-day average daily range,
target 1R (and 2R), exit by 16:55 ET. MGC costs."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold
OUT = os.path.join(os.path.dirname(__file__), "..", "reports")
lab = gold.Lab(gold.load_m1()); et = lab.et
sess = (et - pd.Timedelta(hours=18)).normalize()
rng = pd.Series(lab.mh, index=sess).groupby(level=0).max() - pd.Series(lab.ml, index=sess).groupby(level=0).min()
atr = rng.rolling(14).mean().shift(1)
df = pd.DataFrame({"et": et, "i": np.arange(len(et))})
f = df[(et.hour == 18) & (et.minute == 0)].copy()
f["atr"] = atr.reindex(f["et"].dt.normalize()).to_numpy()
f = f.dropna(subset=["atr"])
ei = f["i"].to_numpy(np.int64); dl = np.searchsorted(lab.utc_ns, lab.cut_ns[ei]).astype(np.int64)
en = lab.mo[ei]; risk = f["atr"].to_numpy()
out = []
for rr in [1.0, 2.0]:
    R, ex, oc = gold._simulate_all(lab.mo, lab.mh, lab.ml, lab.mc, ei, dl, np.ones(len(ei), np.int64), en.astype(float),
                                   (en - risk).astype(float), rr, 0.0)
    t = pd.DatetimeIndex(f["et"])
    s = pd.Series(R, index=t)
    eq = s.cumsum(); dd = (eq.cummax() - eq).max()
    by = s.groupby(t.year).agg(["count", "mean", "sum"])
    print(f"\n=== target {rr}R: {len(R)} trades, avgR {R.mean():.3f}, total {R.sum():.1f}R, max drawdown {dd:.1f}R,"
          f" target hits {np.mean(oc==1):.0%}, stops {np.mean(oc==-1):.0%}, time exits {np.mean(oc==0):.0%}")
    print(f"median risk ${np.median(risk)*10:,.0f} per MGC contract")
    print(by.round(3).to_string())
    by.to_csv(os.path.join(OUT, f"gold_6pm_by_year_rr{int(rr)}.csv"))
    # buy-and-hold comparison: gold's own drift per day held 18:00 -> 16:55
    px = np.log(lab.mo[dl]) - np.log(en)
    out.append(dict(rr=rr, avgR=R.mean(), totalR=R.sum(), maxddR=dd, pos_years=int((by["sum"] > 0).sum()), years=len(by)))
drift = pd.Series((lab.mo[dl] - en) / risk, index=pd.DatetimeIndex(f["et"]))
print("\nplain hold 6pm->4:55pm next day (no stop/target), avg in R units by year:")
print(drift.groupby(drift.index.year).mean().round(3).to_string())
pd.DataFrame(out).to_csv(os.path.join(OUT, "gold_6pm_summary.csv"), index=False)
