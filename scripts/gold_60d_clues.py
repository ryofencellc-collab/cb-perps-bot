"""Test the two clues from the 60-day dissection in real time (no hindsight), all years + last 60 days.
Clue A: swings started at RSI extremes -> buy when 1h RSI14 < 30, sell when > 70, hold 4h.
Clue B: the 10:00-11:00 ET hour carried most of the drop -> trade 10:00-11:00 ET in the direction of the 60-day trend."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from bot import gold
from gold_60d_dissect import hourly, features, COST
m = gold.load_m1(); b = hourly(m); f = features(b).dropna(subset=["rsi14h", "fwd"])
days = pd.DatetimeIndex(sorted(set(b.index.normalize()))); cut60 = days[-60]
def rep(name, s):
    s = s.dropna(); y = s.groupby(s.index.year).sum()
    l60 = s[s.index >= cut60]
    print(f"{name}: {len(s)} trades, {s.mean():+.2f} pts/trade, pos years {(y>0).sum()}/{len(y)}, "
          f"2026 ${10*y.get(2026,0):+.0f}/MGC, last 60d {len(l60)} trades ${10*l60.sum():+.0f}/MGC")
# A: RSI extremes, non-overlapping 4h
for lo, hi in ((30, 70), (20, 80)):
    sig = np.where(f.rsi14h < lo, 1, np.where(f.rsi14h > hi, -1, 0))
    p = []; nxt = None
    for t, d, fw in zip(f.index, sig, f.fwd):
        if d and (nxt is None or t >= nxt):
            p.append((t, d * fw - COST)); nxt = t + pd.Timedelta(hours=4)
    rep(f"A RSI<{lo} buy / >{hi} sell", pd.Series(dict(p)))
# B: 10-11 ET in trend direction
d17 = b.c[b.index.hour == 16].groupby(b.index[b.index.hour == 16].normalize()).last()
tr = np.sign(d17 - d17.shift(60)).shift(1)
o10 = b.o[b.index.hour == 10]; c10 = b.c[b.index.hour == 10]
dd = tr.reindex(o10.index.normalize()).values
rep("B 10-11am ET with 60d trend", pd.Series(dd * (c10.values - o10.values) - COST, index=o10.index))
rep("B 10-11am ET against trend", pd.Series(-dd * (c10.values - o10.values) - COST, index=o10.index))
# same hour, all hours, for context: with-trend 1h trades per hour
print("\nWith-trend 1-hour trade, avg pts by hour, all 12 years (cost incl.):")
out = {}
for h in range(24):
    oo = b.o[b.index.hour == h]; cc = b.c[b.index.hour == h]
    if len(oo) < 500: continue
    dd = tr.reindex(oo.index.normalize()).values
    out[h] = round(np.nanmean(dd * (cc.values - oo.values) - COST), 2)
print(out)
