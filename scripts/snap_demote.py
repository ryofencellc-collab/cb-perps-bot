import sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from payout_math import *
raw,hed=pd.read_pickle("/tmp/snaph.pkl"); raw,hed=[x.shift(1).reindex(X.index).fillna(0) for x in (raw,hed)]; yr=lambda x:{int(k):round(v*100,1) for k,v in (1+x["2023":]).groupby(x["2023":].index.year).prod().sub(1).items()}
print("Snapback alone, full size, by year: plain",yr(raw),"hedged",yr(hed)); y=raw["2023":]; print("share of all profit since 2023 made in Oct-Dec 2026: %.0f%%"%(y["2026-10":].sum()/y.sum()*100),"hedged %.0f%%"%(hed["2026-10":].sum()/hed["2023":].sum()*100)); print("link of plain with QQQ night",round(raw["2023":].corr(X.N["2023":]),2))
for n,x in (("plain",raw),("hedged",hed)): z=x["2023":]; a=z[:"2026-09"]; print(f"{n}: avg {z.mean()*1e4:.2f} bp a day, before Oct 2026 {a.mean()*1e4:.2f} bp t {a.mean()/a.std()*len(a)**.5:.1f}")
two=(1+X.D)*(1+X.N)-1; 
for n,w in (("Two Shifts",0),("+ half snapback plain",raw),("+ half snapback hedged",hed)):
    q=((1+two)*(1+.5*w)-1)["2023":]; e=(1+q).cumprod(); s=lambda z:z.mean()/z.std()*252**.5; print(f"{n:24s} since 2023 ROI {(e.iloc[-1]**(252/len(q))-1)*100:.0f}% per risk {s(q):.2f} | 2026 {((1+q['2026':]).prod()-1)*100:+.0f}% | 2026 to Sep {((1+q['2026-01':'2026-09']).prod()-1)*100:+.0f}%")
N=40000; r=np.random.default_rng(5); h=hed["2023":].mean(); print("\nbelieved snapback edge: was 6.7 bp; now hedged average %.2f x 0.76 luck = %.2f bp"%(h*1e4,h*.76e4))
import payout_math as pm
for lab,e3 in (("new belief",h*.76),("snapback worth nothing",0.)):
    pm.m[2]=e3; Z=draws(X["2023":].assign(S=hed["2023":]),N,301); print(lab)
    for nm,q in (("Two Shifts only",(1,1,0)),("day 1.5, night 1, no snapback",(1.5,1.,0)),("day 2, night 1, no snapback",(2.,1.,0)),("half snapback",(1,1,.5)),("math sizes",(1.5,.75,1.))):
        o=sim(Z,*map(float,q),1.,0,0.,FEE); s=stat(o); p=sim(Z,*map(float,q),1.,3,.75,FEE); print(f"   {nm:32s} avg week ${s['avgweek']:.0f} middle year ${1e4*s['mid']:,.0f} bad ${1e4*s['bad']:,.0f} losing {s['lose']:.0%} 25% drop {s['p25']:.1%} | payday 75%: ${p[:,3].mean():.0f} a week, $9,000+ {(p[:,2]>=9000).mean():.0%}")
