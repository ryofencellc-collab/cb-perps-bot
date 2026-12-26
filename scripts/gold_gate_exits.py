"""Exits for the two gate families (targets 0.75-3R, breakeven at 50%/68% of the way), chosen on 2015-2022.
A: evening + big stop (15m, body stop): hour>=16.2, risk>=0.194% of price, risk>=0.152 x 14-day range
B: volatile + volume + push (15m, wick stop): 14-day range>=1.40% of price, inversion candle volume>=1.33x
   its 20-bar average, last-hour move >= 0.079 ranges in the trade's direction
Also: overlap of A and B and the combined portfolio (one trade per session start per night)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold
from scripts import gold_lab as G
from scripts.gold_gates2 import build
from scripts.direction_macro import fred
OUT = os.path.join(os.path.dirname(__file__), "..", "reports")

lab = gold.Lab(gold.load_m1()); et = lab.et
skey = (et - pd.Timedelta(hours=18)).normalize()
hi = pd.Series(lab.mh, index=skey).groupby(level=0).max(); lo = pd.Series(lab.ml, index=skey).groupby(level=0).min()
atr = (hi - lo).rolling(14).mean().shift(1)
didx = pd.date_range("2014-01-01", "2026-12-31")
dollar = fred("DTWEXBGS", didx); ry = fred("DGS10", didx) - fred("T5YIE", didx); vix = fred("VIXCLS", didx)
macro = {"dollar_change_1m_with": np.log(dollar / dollar.shift(30)), "real_yield_change_1m_with": ry - ry.shift(30),
         "vix": vix, "vix_change_1w": np.log(vix / vix.shift(7))}

def exits(stop):
    F = build(lab, 15, stop, atr, hi.shift(1), lo.shift(1), macro)
    res = {}
    for rr in (0.75, 1.0, 1.5, 2.0, 3.0):
        for be in (0.0, 0.5, 0.68):
            parts = [lab.run(lab.signals(sm, 15, 540, stop), rr, be)["R"].to_numpy() for sm in G.SESSIONS.values()]
            res[(rr, be)] = np.concatenate(parts)
    return F, res

FA, RA = exits(0); FB, RB = exits(1)
gA = ((FA.hour >= 16.2) & (FA.risk_bps >= 19.4) & (FA.risk_atr >= 0.152)).to_numpy()
gB = ((FB.atr_bps >= 140) & (FB.inv_volume_ratio >= 1.33) & (FB.r1h_with >= 0.079)).to_numpy()
rows = []
for name, F, R, g in (("A evening+big stop", FA, RA, gA), ("B volatile+volume+push", FB, RB, gB)):
    tr = np.asarray(pd.DatetimeIndex(F.time) < "2023-01-01")
    for (rr, be), r in R.items():
        x = r[g]; t = tr[g]
        by = pd.Series(x, index=pd.DatetimeIndex(F.time[g])).groupby(lambda d: d.year).sum()
        rows.append(dict(family=name, target_R=rr, breakeven=be, trades=len(x), train_avgR=x[t].mean(),
                         hold_avgR=x[~t].mean(), win=(x > 0).mean(), pos_years=f"{(by > 0).sum()}/{len(by)}"))
E = pd.DataFrame(rows); E.to_csv(os.path.join(OUT, "gold_gate_exits.csv"), index=False)
pd.set_option("display.width", 200)
print(E.round(3).to_string(index=False))
for fam in E.family.unique():
    e = E[E.family == fam]; b = e.loc[e.train_avgR.idxmax()]
    print(f"\n{fam}: best exit on training = target {b.target_R}R, breakeven {b.breakeven} -> train {b.train_avgR:.3f}R, 2023-2026 {b.hold_avgR:.3f}R")
# overlap and combined (1:1, as found)
ka = set(zip(FA.time[gA].astype(str), FA.session[gA])); kb = set(zip(FB.time[gB].astype(str), FB.session[gB]))
print(f"\nA trades {len(ka)}, B trades {len(kb)}, same entry in both: {len(ka & kb)}")
a = pd.DataFrame({"time": FA.time[gA].values, "session": FA.session[gA].values, "R": RA[(1.0, 0.0)][gA]})
b = pd.DataFrame({"time": FB.time[gB].values, "session": FB.session[gB].values, "R": RB[(1.0, 0.0)][gB]})
C = pd.concat([a, b]).drop_duplicates(["time", "session"]).sort_values("time")
eq = C.R.cumsum(); by = C.groupby(C.time.dt.year).R.sum()
print(f"A+B combined: {len(C)} trades ({len(C)/12:.0f}/yr), avg {C.R.mean():.3f}R, total {C.R.sum():.0f}R, "
      f"max drawdown {(eq.cummax()-eq).max():.1f}R, positive years {(by>0).sum()}/{len(by)}")
print("by year:", by.round(1).to_dict())
mA = pd.Series(a.R.values, index=a.time).resample("ME").sum(); mB = pd.Series(b.R.values, index=b.time).resample("ME").sum()
print("monthly correlation A vs B:", round(pd.concat([mA, mB], axis=1).fillna(0).corr().iloc[0, 1], 2))
C.to_csv(os.path.join(OUT, "gold_gates_AB_trades.csv"), index=False)
