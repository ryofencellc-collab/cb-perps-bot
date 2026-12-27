import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from bot import gold
m = gold.load_m1()
utc = pd.DatetimeIndex(m.utc).tz_convert("UTC").as_unit("ns"); uns = utc.asi8
o = m.o.to_numpy(); c = m.c.to_numpy()
def at(ts, tol=10):
    """open of first minute at/after ts, within tol minutes"""
    w = pd.DatetimeIndex(ts).tz_convert("UTC").as_unit("ns").asi8
    i = np.searchsorted(uns, w); j = np.minimum(i, len(uns)-1)
    ok = (i < len(uns)) & (uns[j]-w <= tol*60e9) & (uns[j]-w >= 0)
    return np.where(ok, o[j], np.nan)
D = pd.date_range("2015-01-02", "2026-12-24", freq="B")
U = lambda h, mi=0: (D + pd.Timedelta(hours=h, minutes=mi)).tz_localize("UTC")
E = lambda h, mi=0, d=0: (D + pd.Timedelta(days=d, hours=h, minutes=mi)).tz_localize("America/New_York")
pa, pe, pu = at(U(0)), at(U(8)), at(U(14, 30)); px = at(E(16, 50))
cl = pd.Series(px, index=D).ffill()
trend = np.sign(cl - cl.shift(60)).shift(1).to_numpy()   # known at prior close
p930, p1540 = at(E(9, 30)), at(E(15, 40))
X = pd.DataFrame(dict(asia=pe-pa, eur=pu-pe, us=px-pu, a0=pa, u0=pu), index=D)
prevus = X.us.shift(1)
def trades(cost):
    out = {}
    A = (X.asia - cost); S = (-X.us - cost)
    out["P1 long Asia + short US"] = pd.concat([pd.DataFrame(dict(p=A, b=X.a0)), pd.DataFrame(dict(p=S, b=X.u0))])
    out["S1 long Asia"] = pd.DataFrame(dict(p=A, b=X.a0))
    out["S2 short US"] = pd.DataFrame(dict(p=S, b=X.u0))
    out["S3 Asia follows prior US"] = pd.DataFrame(dict(p=np.sign(prevus)*X.asia-cost, b=X.a0))
    day = pd.Series(p1540-p930, index=D); up = day > 0
    nxt = pd.Series(p930, index=D).shift(-1); nd = pd.Series(p1540, index=D).shift(-1)
    base = pd.Series(p1540, index=D)
    g = pd.concat([pd.DataFrame(dict(p=(nxt-base-cost)[up], b=base[up])), pd.DataFrame(dict(p=(nxt-nd-cost)[up], b=nxt[up]))])
    out["S4 Golden System"] = g
    t = pd.Series(trend, index=D)
    out["S5 P1 with 60d trend"] = pd.concat([pd.DataFrame(dict(p=A[t>0], b=X.a0[t>0])), pd.DataFrame(dict(p=S[t<0], b=X.u0[t<0]))])
    return out
def row(n, d):
    d = d.dropna(); bp = d.p/d.b*1e4; day = bp.groupby(level=0).sum()
    t = day.mean()/day.std()*np.sqrt(len(day))
    ix = d.index; pre = bp[ix < "2024-07-22"].mean(); mid = bp[(ix >= "2024-07-22") & (ix <= "2026-08-07")].mean(); post = bp[ix > "2026-08-07"].mean()
    y = d.p.groupby(ix.year).sum()*10
    return dict(rule=n, n=len(d), bp=round(bp.mean(),2), t=round(t,2), before_pub=round(pre,2), pub_sample=round(mid,2), after_pub=round(post,2),
      sharpe=round(day.mean()/day.std()*np.sqrt(252),2), pos=f"{(y>0).sum()}/{len(y)}", usd25=round(y.get(2025,0)), usd26=round(y.get(2026,0)))
if __name__ == "__main__":
    pd.set_option("display.width", 220)
    for cost in (0, .35, .70):
        R = pd.DataFrame([row(k, v) for k, v in trades(cost).items()]); print(f"\nCOST {cost}"); print(R.to_string(index=False))
        if cost == .35: R.to_csv(os.path.join(os.path.dirname(__file__), "..", "reports", "gold_eastwest.csv"), index=False)
    b = pd.DataFrame(dict(asia=X.asia/X.a0, eur=X.eur/X.a0, us=X.us/X.a0))*1e4
    print("\nAverage move per day in bps, before costs"); print(b.groupby(b.index.year).mean().round(1).to_string())
    print("missing", X.isna().mean().round(3).to_dict())
