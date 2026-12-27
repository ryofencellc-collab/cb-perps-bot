"""Rounds C, D, E of reports/gold_structural_prereg.md"""
import os, sys
import numpy as np, pandas as pd
from math import log, sqrt, exp, erf
R=os.path.join(os.path.dirname(__file__),".."); pd.set_option("display.width",200)
def y1(t): 
    d=pd.read_csv(f"{R}/gx/{t}_1d.csv.gz"); d.columns=[x.strip().lower() for x in d.columns]; return d.assign(date=pd.to_datetime(d.date)).set_index("date")
ncdf=lambda x:.5*(1+erf(x/sqrt(2)))
def bs(S,K,T,v,call,q=0.):
    d1=(log(S/K)+(q+v*v/2)*T)/(v*sqrt(T)); d2=d1-v*sqrt(T); df=exp(-q*T)
    return S*ncdf(d1)-K*df*ncdf(d2) if call else K*df*ncdf(-d2)-S*ncdf(-d1)
def rep(nm,x,per):
    x=x.dropna(); f=lambda z: f"{z.mean()*100:+.2f}%/trade t {z.mean()/z.std()*sqrt(len(z)):.1f} n{len(z)}" if len(z)>3 else "-"
    y=x.groupby(x.index.year).sum(); e=x.cumsum()
    print(f"{nm:34s} all {f(x)} | <2015 {f(x[:'2014'])} | 15-22 {f(x['2015':'2022'])} | 23-26 {f(x['2023':])} | worst {x.min()*100:.0f}% drop {(e-e.cummax()).min()*100:.0f}% up yrs {(y>0).sum()}/{len(y)} 2025 {y.get(2025,0)*100:+.0f}% 2026 {y.get(2026,0)*100:+.0f}%")
g=y1("GLD").close; gv=y1("GVZ").close.reindex(g.index).ffill(limit=3)/100
rv=g.pct_change().rolling(21).std()*sqrt(252)
if __name__=="__main__":
    f21=np.log(g).diff().rolling(21).std().shift(-21)*sqrt(252); d=pd.concat([gv,f21,rv],axis=1).dropna(); d.columns=["iv","fut","past"]
    print("GVZ minus what gold then did (vol points):",{a:round((d.iv-d.fut)[a:b].mean()*100,1) for a,b in (("2008","2014"),("2015","2022"),("2023","2026"),("2026","2026"))})
    print("\nC. return on max risk per trade, iron condor 1sd/2sd, 21 trading days (~30 cal days)")
    ff=pd.read_csv(f"{R}/data/macro/fred_DFF.csv"); ff.columns=["d","r"]; ff=(pd.to_numeric(ff.r,errors="coerce").set_axis(pd.to_datetime(ff.d))/100).reindex(g.index).ffill()
    def condor(off=0,filt=False,s1=1.,s2=2.,fee=.12,skew=0.,side="both"):
        out={}
        for i in range(260+off,len(g)-21,21):
            S,v=g.iloc[i],gv.iloc[i]
            if not v==v or (filt and not v>rv.iloc[i]): continue
            T=21/252; w=v*sqrt(T)*S; X=g.iloc[i+21]; q=ff.iloc[i]; cr=0; pay=0
            for sg in ((1,-1) if side=="both" else (1,) if side=="call" else (-1,)):
                k1=round(S+sg*s1*w); k2=round(S+sg*s2*w); 
                if k1==k2: k2+=sg
                cr+=bs(S,k1,T,v,sg>0,q)-bs(S,k2,T,v*(1+skew),sg>0,q); pay+=max(0,sg*(X-k1))-max(0,sg*(X-k2)); wid=abs(k2-k1)
            cr-=fee if side=="both" else fee/2; out[g.index[i+21]]=(cr-pay)/(wid-cr)
        return pd.Series(out)
    for nm,k in (("condor always",{}),("condor when IV>past vol",dict(filt=True)),(" wings cost 10% more vol",dict(skew=.1)),(" call side only",dict(side="call")),(" put side only",dict(side="put"))): rep(nm,condor(**k),12)
    print(" start-day luck, avg per trade 15-22 / 23-26:",[f"{condor(off=o)['2015':'2022'].mean()*100:+.0f}/{condor(off=o)['2023':].mean()*100:+.0f}" for o in range(0,21,3)])
    tr=np.sign(g-g.shift(60))
    def ladder(side,hair=.01,fee=.06,s1=1.,s2=2.):
        """daily 1/21 position; return on max risk, booked at expiry"""
        out={}
        for i in range(60,len(g)-21):
            S,v=g.iloc[i],gv.iloc[i]-hair
            if not v==v: continue
            sg=-1 if side=="put" else 1 if side=="call" else (-1 if tr.iloc[i]>0 else 1)
            if side=="flip": sg=1 if tr.iloc[i]>0 else -1
            T=21/252; w=v*sqrt(T)*S; k1=S+sg*s1*w; k2=S+sg*s2*w; q=ff.iloc[i]; q=q if q==q else 0
            cr=bs(S,k1,T,v,sg>0,q)-bs(S,k2,T,v,sg>0,q)-fee; X=g.iloc[i+21]; wid=abs(k2-k1)
            out[g.index[i+21]]=(cr-max(0,min(wid,sg*(X-k1))))/(wid-cr)
        return pd.Series(out).resample("ME").mean()
    print("\nC2. credit spreads averaged over all start days, monthly return on max risk")
    for sd in ("put","call","trend","flip"): rep("sell "+{"put":"puts always","call":"calls always","trend":"WITH trend (2-sided)","flip":"against trend"}[sd],ladder(sd),12)
    rep(" with trend, double fees",ladder("trend",fee=.12),12); rep(" with trend, 0.5sd/1.5sd",ladder("trend",s1=.5,s2=1.5),12)
    print("\nD. short both leveraged gold-miner funds, weekly rebalance, $1 total short ($0.50 each)")
    for a,b in (("NUGT","DUST"),("JNUG","JDST"),("UGL","GLL")):
        A,B=y1(a),y1(b); z=pd.concat([A["adj close"],B["adj close"]],axis=1).dropna().resample("W-FRI").last().pct_change().dropna()
        for bc in (.05,.10,.20): rep(f"{a}+{b} borrow {bc:.0%}",-(z.iloc[:,0]+z.iloc[:,1])/2-bc/52-.0005,52)
    print("\nE. crowded positioning")
    c=pd.read_csv(f"{R}/gx/cot_gold.csv.gz",low_memory=False); c["d"]=pd.to_datetime(c["Report_Date_as_YYYY-MM-DD"]); c=c.sort_values("d").drop_duplicates("d").set_index("d")
    net=(c.M_Money_Positions_Long_All.astype(float)-c.M_Money_Positions_Short_All.astype(float))/c.Open_Interest_All.astype(float)
    pct=net.rolling(156,min_periods=104).apply(lambda x:(x[:-1]<x[-1]).mean(),raw=True)
    sig=pd.Series(np.where(pct>.9,-1,np.where(pct<.1,1,0)),index=pct.index).where(pct.notna()); sig.index=sig.index+pd.Timedelta(days=6); sig=sig[~sig.index.duplicated()].sort_index()
    pos=sig.reindex(g.index.union(sig.index)).ffill(limit=8).reindex(g.index); w=(pos.shift(1)*g.pct_change()-pos.diff().abs()*.0001).dropna()
    for nm,m in (("crowded fade",w),(" longs",w[pos.shift(1)>0]),(" shorts",w[pos.shift(1)<0])): rep(nm+" (daily)",m,252)
    print(" now: net pos percentile",round(pct.iloc[-1],2),pct.index[-1].date())
