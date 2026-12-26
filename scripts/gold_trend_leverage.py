"""60-day gold trend (long/short, daily closes) on a $10k account at different leverage.
Leverage = position value / account value, reset daily. Costs: 0.35 pt per side change. No financing charge."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from bot import gold
from gold_reasons import price_at, COST
m = gold.load_m1(); et = pd.DatetimeIndex(m.et).as_unit("ns")
ed = pd.DatetimeIndex(sorted(set(et.normalize()))); ed = ed[ed.dayofweek < 5]
cl = pd.Series(price_at(et.asi8, m.c.to_numpy(), ed + pd.Timedelta("16:59:00")), index=ed).dropna()
sig = np.sign(cl - cl.shift(60)).shift(1)
r = (sig * cl.pct_change() - sig.diff().abs().fillna(0) / 2 * COST / cl.shift(1)).dropna()
vol = cl.pct_change().rolling(20).std().shift(1) * np.sqrt(252)
rows = []
def run(name, lev):
    lev = lev.reindex(r.index).fillna(0) if hasattr(lev, "reindex") else lev
    eq = 10000 * (1 + lev * r).clip(lower=0).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    yr = eq.groupby(eq.index.year).last(); start = pd.concat([pd.Series([10000.0]), yr.iloc[:-1]]).values
    yret = (yr.values / start - 1) * 100
    wiped = (eq <= 2000).any()
    rows.append(dict(version=name, end_value=round(eq.iloc[-1]), max_drop_pct=round(dd * 100),
                     worst_year_pct=round(yret.min()), y2025_pct=round(yret[list(yr.index).index(2025)]),
                     y2026_pct=round(yret[-1]), down_80pct_ever=wiped,
                     y2015_22_avg_pct=round(np.mean(yret[:8]), 1)))
for L in (1, 2, 3, 5):
    run(f"{L}x fixed", L)
for tv in (0.15, 0.25, 0.40):
    run(f"sized to {int(tv*100)}% yearly swings (cap 5x)", (tv / vol).clip(upper=5))
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string(index=False))
print("gold yearly swing now:", round(vol.iloc[-1]*100), "%; 1 MGC =", round(cl.iloc[-1]*10), "$ = ", round(cl.iloc[-1]*10/10000,1), "x on $10k")
