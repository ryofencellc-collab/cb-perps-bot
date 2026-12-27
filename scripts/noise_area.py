import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__),".."))
import numpy as np, pandas as pd
from numba import njit
from bot import gold
R=os.path.join(os.path.dirname(__file__),"..")
def grid(inst,dirn=None):
    m=gold.load_m1(data_dir=dirn or f"{R}/mkt",pattern=f"{inst}_m1_*.csv.gz"); et=pd.DatetimeIndex(m.et); mi=et.hour*60+et.minute-570; k=(mi>=0)&(mi<390); m=m[k]; mi=mi[k]; d=et[k].normalize()
    days=pd.DatetimeIndex(np.unique(d)); di=days.get_indexer(d); n=len(days); O,C,TP,V=(np.full((n,390),np.nan) for _ in range(4)); O[di,mi]=m.o.values; C[di,mi]=m.c.values; TP[di,mi]=(m.h.values+m.l.values+m.c.values)/3; V[di,mi]=m.v.values
    ok=(np.isfinite(C[:,:5]).any(1))&(np.isfinite(C[:,-30:]).any(1))&(np.isfinite(C).sum(1)>=200); O,C,TP,V,days=O[ok],C[ok],TP[ok],V[ok],days[ok]
    op=np.array([r[np.isfinite(r)][0] for r in O]); F=pd.DataFrame(C).ffill(axis=1).values; F=np.where(np.isfinite(F),F,op[:,None]); NX=np.c_[np.where(np.isfinite(O[:,1:]),O[:,1:],F[:,:-1]),F[:,-1]]  # NX[t] = fill just after minute t closes
    v=np.nan_to_num(V); vw=np.cumsum(np.nan_to_num(TP)*v,1)/np.where(np.cumsum(v,1)>0,np.cumsum(v,1),np.nan); vw=np.where(np.isfinite(vw),vw,op[:,None]); return days,op,F,NX,vw
def run(G,look=14,mult=1.,first=30,step=30,cost=.5e-4,tv=.02,cap=4.,side=0,shift=0):
    days,op,F,NX,vw=G; n=len(days); mv=np.abs(F/op[:,None]-1); cs=np.cumsum(np.vstack([np.zeros((1,390)),mv]),0); sig=np.full_like(mv,np.nan); sig[look:]=(cs[look:n]-cs[:n-look])/look
    cl=F[:,-1]; r=np.r_[np.nan,cl[1:]/cl[:-1]-1]; sd=pd.Series(r).rolling(14).std().shift(1).values; pc=np.r_[np.nan,cl[:-1]]; return days,_loop(op,F,NX,vw,sig,pc,sd,mult,first,step,cost,tv,cap,side,shift)
@njit
def _loop(op,F,NX,vw,sig,pc,sd,mult,first,step,cost,tv,cap,side,shift):
    n=len(op); out=np.full((n,3),np.nan)
    for i in range(n):
        if not (sig[i,30]==sig[i,30] and sd[i]==sd[i] and pc[i]==pc[i]): continue
        lev=min(cap,tv/sd[i]); eq=1.; pos=0.; last=0.; tr=0; ln=0.
        for t in range(first-1,360+1,step):
            c=F[i,t]; up=max(op[i],pc[i])*(1+mult*sig[i,t]); lo=min(op[i],pc[i])*(1-mult*sig[i,t]); w=0.
            if c>max(up,vw[i,t]) and side>=0: w=lev
            elif c<min(lo,vw[i,t]) and side<=0: w=-lev
            if w!=pos:
                p=NX[i,min(t+shift,389)]
                if pos!=0: eq*=1+pos*(p/last-1)
                eq*=1-abs(w-pos)*cost; pos=w; last=p; tr+=1
        if pos!=0: eq*=1+pos*(F[i,389]/last-1); eq*=1-abs(pos)*cost
        out[i,0]=eq-1; out[i,1]=tr; out[i,2]=lev
    return out
def stat(d,q):
    s=pd.Series(q,index=d).dropna(); sh=lambda z:z.mean()/z.std()*np.sqrt(252) if len(z)>30 else np.nan; e=(1+s).cumprod(); y=((1+s).groupby(s.index.year).prod()-1)*100; return s,sh,dict(ROI=(e.iloc[-1]**(252/len(s))-1)*100,drop=(e/e.cummax()-1).min()*100,risk=sh(s),before=sh(s[:"2024-05-09"]),after=sh(s["2024-05-10":]),**{str(k):y.get(k,np.nan) for k in range(2015,2027)})
if __name__=="__main__":
    pd.set_option("display.width",240); GR={k:grid(i,dr) for k,i,dr in (("Nasdaq","usatechidxusd",None),("S&P","usa500idxusd",None),("Gold","xauusd",f"{R}/data/gold"),("Silver","xagusd",None),("Oil","lightcmdusd",None),("Copper","coppercmdusd",None))}; rows=[]
    for k,G in GR.items():
        for c in ((0,.5,1,2) if k in("Nasdaq","S&P") else (0,1.5)): d,o=run(G,cost=c*1e-4); s,sh,x=stat(d,o[:,0]); rows.append(dict(market=k,cost_bp=c,days=len(s),trades=np.nanmean(o[:,1]),**x))
    for sd in (1,-1): d,o=run(GR["Nasdaq"],side=sd); rows.append(dict(market="Nasdaq "+("longs" if sd>0 else "shorts"),cost_bp=.5,days=0,trades=np.nanmean(o[:,1]),**stat(d,o[:,0])[2]))
    d,o=run(GR["Nasdaq"],shift=1); rows.append(dict(market="Nasdaq 1 min late",cost_bp=.5,days=0,trades=0,**stat(d,o[:,0])[2])); d,o=run(GR["Nasdaq"],cap=1.); rows.append(dict(market="Nasdaq max 1x",cost_bp=.5,days=0,trades=0,**stat(d,o[:,0])[2])); d,o=run(GR["Nasdaq"],cap=2.); rows.append(dict(market="Nasdaq max 2x",cost_bp=.5,days=0,trades=0,**stat(d,o[:,0])[2]))
    T=pd.DataFrame(rows); print(T.round(2).to_string(index=False,formatters={c:"{:.0f}".format for c in ["ROI","drop"]+[str(y) for y in range(2015,2027)]})); T.to_csv(f"{R}/reports/noise_area.csv",index=False)
    for k in("Nasdaq","S&P"):
        Z=[]
        for l in (7,14,21,40,60):
            for m_ in (.7,.85,1.,1.2,1.5):
                for f in (30,60):
                    for st in (15,30,60): d,o=run(GR[k],look=l,mult=m_,first=f,step=st); s,sh,x=stat(d,o[:,0]); Z.append((x["before"],x["after"],x["2026"]))
        Z=np.array(Z); print(k,"150 nearby settings: positive after publication %.0f%%, positive 2026 %.0f%%, middle per-risk before %.2f after %.2f"%((Z[:,1]>0).mean()*100,(Z[:,2]>0).mean()*100,*np.median(Z[:,:2],0)))
    pd.to_pickle({k:pd.Series(run(G,cost=(.5 if k in("Nasdaq","S&P") else 1.5)*1e-4)[1][:,0],index=G[0]) for k,G in GR.items()},"/tmp/noise.pkl"); print("Nasdaq leverage used now %.2f"%run(GR["Nasdaq"])[1][-1,2], GR["Nasdaq"][0][-1])
