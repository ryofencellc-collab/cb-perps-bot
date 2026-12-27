import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__),".."))
import numpy as np, pandas as pd
from bot.gold_sized import LOOKS, LS_LOOKS
ROOT=os.path.join(os.path.dirname(__file__),".."); pd.set_option("display.width",230)
rd=lambda f:pd.read_csv(f,index_col=0,parse_dates=True)
WD=rd(f"{ROOT}/wd/wide.csv.gz"); LV=rd(f"{ROOT}/wd/lev.csv.gz"); IX=WD.index[WD.SPY.notna()]; WD=WD.reindex(IX); LV=LV.reindex(IX)
def cry(s):
    d=pd.read_csv(f"{ROOT}/data/{s}-USD_1h.csv.gz"); t=pd.to_datetime(d.iloc[:,0],utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None); x=pd.Series(d.close.values,index=t); x=x[x.index.hour<=15]; return x.groupby(x.index.normalize()).last().reindex(IX)
CR=pd.DataFrame({s:cry(s) for s in ("BTC","ETH","LTC","XRP","LINK","SOL","DOGE","AVAX","BCH","DOT","XLM")})
f=pd.read_csv(f"{ROOT}/data/macro/fred_DFF.csv").set_axis(["d","r"],axis=1); FF=(pd.to_numeric(f.r,errors="coerce").set_axis(pd.to_datetime(f.d))/100).ffill().shift(2).reindex(IX,method="ffill")
one=lambda n:pd.read_csv(f"{ROOT}/data/{n}_1d.csv.gz",parse_dates=["date"]).set_index("date").close.reindex(IX).ffill()
DELAY=2
def book(px,W,cost,target=None,cap=2.,crypto=False,every=None):
    """W decided at close t, live from close t+1. cap = max gross exposure."""
    r=px.pct_change(fill_method=None).clip(-.95,3).fillna(0); W=W.fillna(0)
    if every=="W": W=W[IX.dayofweek==4].reindex(IX).ffill().fillna(0)
    if target:
        raw=(W.shift(DELAY)*r).sum(axis=1); v=raw.ewm(span=40,min_periods=20).std()*np.sqrt(252); k=(target/v).replace(np.inf,np.nan).clip(upper=50).fillna(0)
        if every=="W": k=k[IX.dayofweek==4].reindex(IX).ffill().fillna(0)
        W=W.mul(k,axis=0)
    g=W.abs().sum(axis=1); W=W.mul((cap/g).clip(upper=1).fillna(0),axis=0); H=W.shift(DELAY).fillna(0); L=H.clip(lower=0).sum(axis=1); S=-H.clip(upper=0).sum(axis=1); T=H.diff().abs().sum(axis=1)
    q=(H*r).sum(axis=1)-T*cost
    if crypto: q+=FF.sub(.003).clip(lower=0)/252-(L+S)*.10/252
    else: ch=1-L; q+=ch.clip(0,1)*FF.sub(.003).clip(lower=0)/252+ch.clip(upper=0)*(FF+.015)/252-S*.01/252
    return q,W
def strength(px):
    v=px.pct_change(fill_method=None).ewm(span=60,min_periods=40).std(); return sum((px/px.shift(k)-1)/(v*np.sqrt(k)) for k in (21,63,126,252))/4,v
def top(px,n,short=False,longs=True,k_live=252):
    s,v=strength(px); s=s.where(px.notna()&px.shift(k_live).notna()); ok=s.notna().sum(axis=1)>=max(8,2*n); rk=s.rank(axis=1,ascending=False); rb=s.rank(axis=1); iv=(.01/v)
    W=pd.DataFrame(0.,index=px.index,columns=px.columns)
    if longs: W=W+((rk<=n)&(s>0))*iv
    if short: W=W-((rb<=n)&(s<0))*iv
    return W.where(ok,0.).fillna(0)
def frozen(px,ls=False):
    lk=LS_LOOKS if ls else LOOKS; s=sum((px>px.shift(k)).astype(float).where(px.shift(k).notna()) for k in lk)/len(lk); s=2*s-1 if ls else s; v=px.pct_change(fill_method=None).ewm(span=30,min_periods=30).std(); return s*(.01/v)
def build():
    B={}; ten=pd.concat([WD[["SPY","QQQ","IWM","EFA","EEM","TLT","GLD","USO","UUP"]],CR[["BTC"]]],axis=1); c8=CR[["BTC","ETH","LTC","XRP","LINK","SOL","DOGE","AVAX"]]
    B["P1 leaders"]=book(WD,top(WD,5),5e-4,.25,2.,every="W"); B["P2 leaders - laggards"]=book(WD,top(WD,5,True),5e-4,.25,2.,every="W")
    B["P3 leveraged leaders"]=book(LV,top(LV,3),10e-4,.40,1.,every="W"); B["P4 ten markets"]=book(ten,frozen(ten),5e-4,.25,2.); B["P5 ten markets L/S"]=book(ten,frozen(ten,True),5e-4,.25,2.)
    B["P6 crypto trend L/S"]=book(c8,frozen(c8,True),10e-4,.40,2.,True); B["P7 crypto lead - lag"]=book(CR,top(CR,3,True),10e-4,.40,2.,True,every="W")
    t=LV[["TQQQ"]]; B["P8 TQQQ + rule"]=book(t,frozen(t),10e-4,.40,1.)
    vx,v3=one("VIX"),one("VIX3M"); z=LV[["SVXY","VIXY"]]; B["P9 fear trade"]=book(z,pd.DataFrame({"SVXY":(vx<v3).astype(float),"VIXY":(vx>=v3).astype(float)*.5},index=IX).where(z.notna(),0),10e-4,.25,1.)
    q=WD.QQQ; d=q.diff(); u=d.clip(lower=0).ewm(alpha=.5).mean(); dn=(-d.clip(upper=0)).ewm(alpha=.5).mean(); rs=100*u/(u+dn); m=q.rolling(200).mean(); h=[];on=0
    for a,b,c_ in zip(rs,q,m): on=1 if (a<10 and b>c_) else 0 if a>60 else on; h.append(on)
    B["P10 dip buying 2x"]=book(WD[["QQQ"]],pd.DataFrame({"QQQ":np.array(h)*2.},index=IX),5e-4,None,2.); return B
cut=lambda q:q[q.ne(0).idxmax():]
def line(nm,q,ret=False):
    q=q.dropna(); x=q-FF.reindex(q.index)/252; sh=lambda a,b:(lambda z:z.mean()/z.std()*np.sqrt(252) if len(z)>60 and z.std()>0 else np.nan)(x[a:b]); y=(1+q).groupby(q.index.year).prod()-1; e=(1+q).cumprod()
    o=dict(name=nm,since=q.index[0].year,ROI=(e.iloc[-1]**(252/len(q))-1)*100,drop=(e/e.cummax()-1).min()*100,risk=sh(None,None),r16_22=sh("2016","2022"),r23_25=sh("2023","2025"),r26=sh("2026","2026"),**{str(k):y.get(k,np.nan)*100 for k in range(2018,2027)}); return o
if __name__=="__main__":
    B=build(); st={}; Q={}
    for k,(q,W) in B.items():
        a=W.abs().sum(axis=1).ne(0).idxmax(); q=q[a:].iloc[3:]; Q[k]=q
    D=pd.DataFrame(Q); v=D.sub(FF/252,axis=0).ewm(span=120,min_periods=60).std().shift(DELAY); w=(1/v).div((1/v).sum(axis=1),axis=0); raw=(w*D.sub(FF/252,axis=0)).sum(axis=1); k=(.25/(raw.ewm(span=60,min_periods=60).std().shift(DELAY)*np.sqrt(252))).clip(upper=4); Q["BLEND of ten"]=(FF/252+raw*k-(k-1).clip(lower=0)*0).dropna()["2007":]
    Q["SPY"]=WD.SPY.pct_change()["2007":]; Q["QQQ"]=WD.QQQ.pct_change()["2007":]; Q["TQQQ hold"]=LV.TQQQ.pct_change().dropna(); Q["BTC hold"]=CR.BTC.pct_change(fill_method=None).dropna()
    T=pd.DataFrame([line(k,q) for k,q in Q.items()]); print(T.round(2).to_string(index=False,formatters={c:"{:.0f}".format for c in ["ROI","drop"]+[str(y) for y in range(2018,2027)]}))
    T.to_csv(f"{ROOT}/reports/printers2026.csv",index=False)
    pre=pd.Series({k:(lambda x:x.mean()/x.std()*np.sqrt(252))((q-FF.reindex(q.index)/252)["2016":"2025"]) for k,q in Q.items() if k[0]=="P"}).sort_values(ascending=False); print("\nrank on data to Dec 2025 -> 2026 ROI:"); [print(f"  {k:24s} {pre[k]:+.2f} -> {T.set_index('name').loc[k,'2026']:+.0f}%") for k in pre.index]
    print("\nP1 holdings now:",B["P1 leaders"][1].iloc[-1].loc[lambda z:z.abs()>0].round(2).to_dict()); print("P2:",B["P2 leaders - laggards"][1].iloc[-1].loc[lambda z:z.abs()>0].round(2).to_dict()); print("P3:",B["P3 leveraged leaders"][1].iloc[-1].loc[lambda z:z.abs()>0].round(2).to_dict())
    print("funds with a year of history by 2008/2016/2026:",[int(WD.shift(252).loc[a:].iloc[0].notna().sum()) for a in ("2008","2016","2026")])
