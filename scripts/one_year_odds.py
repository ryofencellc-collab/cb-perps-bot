"""One-year outcome odds from $10,000 for C5 at increasing risk (liquidation-aware engine, block bootstrap)."""
import sys; sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
import numpy as np, pandas as pd
import universe_lab as U, frontier as F, multi_lab as M
from bot import lab as L
def wild(coins, a, b, vol, lev):
    curves=[]
    for c in coins:
        df=U.DATA[c]; m=(df.index>=a)&(df.index<b)
        curves.append(L.simulate_liq(df[m], U.c5_parts(c,0.3)[m], U.CS[c], 10000/len(coins), vol, lev, band=0.5, decide=L.daily_decide(df.index[m])))
    idx=curves[0].index
    for x in curves[1:]: idx=idx.union(x.index)
    eq=sum(x.reindex(idx).ffill().fillna(10000/len(coins)) for x in curves)
    d=eq.resample('1D').last(); return d.pct_change().dropna()
def boot(r, n=10000, days=365, block=30, seed=3):
    rng=np.random.default_rng(seed); x=r.values; ends=np.empty(n)
    for k in range(n):
        idx=np.concatenate([np.arange(i,i+block) for i in rng.integers(0,len(x)-block,days//block+1)])[:days]
        ends[k]=10000*np.prod(1+x[idx])
    return ends
rows=[]
cases={"BTC+ETH, 2017-2025 (bull-heavy)":(["BTC","ETH"],U.DATA["ETH"].index[0]+pd.Timedelta(days=220)),
       "10 coins, 2022-2025 (hard market)":(F.COINS,F.A)}
for name,(coins,a) in cases.items():
    for vol,lev in [(0.25,3),(0.5,3),(1.0,5),(1.5,10)]:
        r=wild(coins,a,U.HOLDOUT,vol,lev); e=boot(r)
        rows.append({"history":name,"risk":f"{int(vol*100)}% vol, {lev}x","median_end":round(np.median(e)),
                     "P(avg >= $100/day)":round(float((e-10000>=36500).mean()),3),"P(lose >25%)":round(float((e<7500).mean()),3),
                     "P(lose >50%)":round(float((e<5000).mean()),3),"worst 5%":round(np.percentile(e,5))})
pd.set_option("display.width",220); print("One year from $10,000, 10,000 bootstrap paths (30-day blocks)"); print(pd.DataFrame(rows).to_string(index=False))
pd.DataFrame(rows).to_csv("reports/one_year_odds.csv",index=False)
