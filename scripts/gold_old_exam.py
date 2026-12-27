"""Untouched 1975-2004 exam on public monthly-average gold prices (github datasets/gold-prices). Signals wait one extra month,
because monthly averages make neighbouring months look alike and would flatter a trend rule."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from gold_structural import *
p=pd.read_csv(f"{R}/data/gold_monthly_1833.csv"); p=pd.Series(p.Price.values,index=pd.PeriodIndex(p.Date,freq="M"))["1970":]; r=p.pct_change()
f=pd.read_csv(f"{R}/data/macro/fred_DFF.csv"); f.columns=["d","x"]; f=pd.to_numeric(f.x,errors="coerce").set_axis(pd.to_datetime(f.d)); f=(f.groupby(f.index.to_period("M")).mean()/100).reindex(p.index).ffill()
def run(ks,skip,tv,cap,short=False,trend=True):
    s=sum((p>p.shift(k)).astype(float) for k in ks)/len(ks) if trend else pd.Series(1.,index=p.index)
    if short: s=2*s-1
    v=r.rolling(12).std()*sqrt(12)*1.25   # averaging hides ~20% of true swings
    pos=(s*((tv/v).clip(upper=cap) if tv else 1)).shift(1+skip); ch=1-pos
    return pos*r+ch.clip(0,1)*(f-.003).clip(lower=0)/12+ch.clip(upper=0)*(f+.015)/12-pos.clip(upper=0).abs()*.01/12-pos.diff().abs()*2e-4
def show(nm,q):
    out=[]
    for a,b in (("1975","2004"),("1975","1980"),("1981","2000"),("2001","2004"),("2005","2026")):
        z=q[a:b].dropna(); e=(1+z).cumprod(); x=z-f.reindex(z.index)/12; out.append(f"{a[2:]}-{b[2:]}: {(e.iloc[-1]**(12/len(z))-1)*100:5.1f}% Sh {x.mean()/x.std()*sqrt(12):+.2f} dd {(e/e.cummax()-1).min()*100:.0f}%")
    print(f"{nm:30s} "+" | ".join(out))
show("hold gold",run((1,),0,None,1,trend=False)); show("cash",f/12)
for sk in (1,0):
    print("extra month wait" if sk else "no extra wait (flattered)")
    show(" long/cash 25% max 2x",run((1,3,6,12),sk,.25,2)); show(" long/cash 25% max 1x",run((1,3,6,12),sk,.25,1)); show(" long/short 25% max 2x",run((3,6,12),sk,.25,2,True)); show(" long/short 15% max 1x",run((3,6,12),sk,.15,1,True))
print("\nJanuary, 1975-2004, average month change by calendar month (avg of Dec->Jan and Jan->Feb for January):")
q=(r+r.shift(-1))/2; z=q["1975":"2004"]; m=z.groupby(z.index.month); print((m.mean()*100).round(1).to_dict()); w=z[z.index.month==1]; print("January up %d/%d avg %.1f%%, t %.1f vs other months"%((w>0).sum(),len(w),w.mean()*100,(w.mean()-z[z.index.month!=1].mean())/(w.std()/sqrt(len(w))))); print(" 1981-2000 avg Jan %.1f%%, other months %.1f%%"%(z["1981":"2000"][z["1981":"2000"].index.month==1].mean()*100,z["1981":"2000"][z["1981":"2000"].index.month!=1].mean()*100))
