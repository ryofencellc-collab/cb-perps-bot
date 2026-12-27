"""L1 of reports/dayclock_prereg.md: 5-minute opening range breakout on stocks in play"""
import sys, os
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),".."))
import numpy as np, pandas as pd, numba as nb
from bot import gold
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..")
@nb.njit
def sim(O,H,L,C,atr,k0,strict,sf=.1):
    """one day of bars, k0 = bars in the opening range. returns side, gross return, stop size, R"""
    n=len(C); hi=-1e18; lo=1e18; op=np.nan; cl=np.nan
    for t in range(k0):
        if O[t]==O[t]:
            if op!=op: op=O[t]
            cl=C[t]; hi=max(hi,H[t]); lo=min(lo,L[t])
    if not (op==op and cl!=op and atr==atr and atr>0): return 0.,np.nan,np.nan
    s=1. if cl>op else -1.; lv=hi if s>0 else lo; e=np.nan; stop=np.nan; last=np.nan
    for t in range(k0,n):
        if not O[t]==O[t]: continue
        if e!=e:
            if (s>0 and H[t]>=lv) or (s<0 and L[t]<=lv):
                e=max(O[t],lv) if s>0 else min(O[t],lv); stop=e-s*sf*atr
                if strict and ((s>0 and L[t]<=stop) or (s<0 and H[t]>=stop)): return s,-sf*atr/e,sf*atr/e
        else:
            if (s>0 and O[t]<=stop) or (s<0 and O[t]>=stop): return s,s*(O[t]/e-1),sf*atr/e
            if (s>0 and L[t]<=stop) or (s<0 and H[t]>=stop): return s,-sf*atr/e,sf*atr/e
        last=C[t]
    if e!=e: return 0.,np.nan,np.nan
    return s,s*(last/e-1),sf*atr/e
tt=lambda x:x.mean()/x.std()*len(x)**.5 if len(x)>5 else np.nan
def judge(T,top,name,eras=None):
    T=T[(T.rv>=1)].copy(); T["rk"]=T.groupby("d").rv.rank(ascending=False,method="first"); T=T[T.rk<=top]; F=T[T.s!=0]
    print(f"{name}: picked {len(T)}, traded {len(F)}, days {F.d.nunique()}, hit rate {(F.g>0).mean():.0%}, stop size {F.st.median()*100:.2f}% of price")
    for c in (0,2e-4,5e-4,1e-3):
        x=F.g-2*c; w=np.minimum(.01/F.st,.2 if top==20 else 4/top)*(1/ (1 if top==20 else 1)); w=np.minimum(.2,.01/F.st) if top==20 else np.minimum(.8,.01/F.st); day=(x*w).groupby(F.d).sum(); 
        # total 4x cap
        gross=w.groupby(F.d).sum(); day=day*np.minimum(1,4/gross); print(f"   cost {c*1e4:3.0f}bp: per trade {x.mean()*1e4:+6.1f} bp ({(x/F.st).mean():+.2f}R) long {x[F.s>0].mean()*1e4:+.1f} short {x[F.s<0].mean()*1e4:+.1f} | day avg {day.mean()*100:+.2f}% t {tt(day):+.1f} worst {day.min()*100:+.1f}% total {((1+day).prod()-1)*100:+.0f}%"+(" | "+" ".join(f"{a}-{b[2:]} {day[a:b].mean()*1e4:+.0f}bp" for a,b in eras) if eras else ""))
    return F
def broad(strict=True):
    m=pd.read_parquet(f"{R}/ip/m5.parquet"); m.index.names=["ts","t"]; m=m.reset_index(); ts=pd.to_datetime(m.ts,utc=True).dt.tz_convert("America/New_York"); m["d"]=ts.dt.tz_localize(None).dt.normalize(); m["b"]=((ts.dt.hour*60+ts.dt.minute-570)//5); m=m[(m.b>=0)&(m.b<78)]
    D=pd.read_csv(f"{R}/ip/daily.csv.gz"); D.columns=["d","t"]+list(D.columns[2:]); D["d"]=pd.to_datetime(D.d); p=D.pivot(index="d",columns="t"); H,L,C,V=(p[k] for k in("High","Low","Close","Volume")); tr=np.maximum(H-L,np.maximum((H-C.shift()).abs(),(L-C.shift()).abs())); atr=tr.rolling(14).mean().shift(1); av=V.rolling(14).mean().shift(1); pc=C.shift(1); o=[]
    v0=m[m.b==0].pivot_table(index="d",columns="t",values="Volume"); rv=v0/v0.rolling(14,min_periods=10).mean().shift(1)
    for (t,d),g in m.groupby(["t","d"],sort=False):
        if d not in atr.index or t not in atr or d not in rv.index: continue
        a=atr.at[d,t]; r=rv.at[d,t]
        if not (a>.5 and av.at[d,t]>1e6 and pc.at[d,t]>5 and r>=1): continue
        Z=np.full((4,78),np.nan); b=g.b.values; Z[0,b],Z[1,b],Z[2,b],Z[3,b]=g.Open.values,g.High.values,g.Low.values,g.Close.values
        if abs(Z[0,0]/pc.at[d,t]-1)>.6: continue
        s,gr,st=sim(*Z,a,1,strict); o.append((d,t,r,s,gr,st))
    return pd.DataFrame(o,columns="d t rv s g st".split())
def ours():
    import glob; names=sorted({os.path.basename(f).split("_m1")[0] for f in glob.glob(f"{R}/mkt/*ususd_m1_2024.csv.gz")}); names=[n for n in names if n not in {x+"ususd" for x in "qqq iwm dia xlk xle xlf smh tlt".split()}]; o=[]; print("our stocks",len(names))
    for nme in names:
        m=gold.load_m1(data_dir=f"{R}/mkt",pattern=f"{nme}_m1_*.csv.gz"); et=pd.DatetimeIndex(m.et); mi=et.hour*60+et.minute-570; k=(mi>=0)&(mi<390); m=m[k]; mi=np.asarray(mi[k]); d=et[k].normalize(); days=pd.DatetimeIndex(np.unique(d)); di=days.get_indexer(d); Z=np.full((5,len(days),390),np.nan)
        for j,c in enumerate("ohlcv"): Z[j][di,mi]=m[c].values
        h,l=np.nanmax(Z[1],1),np.nanmin(Z[2],1); cl=pd.DataFrame(Z[3]).ffill(axis=1).values[:,-1]; pc=np.r_[np.nan,cl[:-1]]; a=pd.Series(np.maximum(h-l,np.maximum(abs(h-pc),abs(l-pc)))).rolling(14).mean().shift(1).values; v0=np.nansum(Z[4][:,:5],1); rv=v0/pd.Series(v0).rolling(14).mean().shift(1).values
        for i in range(15,len(days)):
            if rv[i]>=1 and abs(Z[0][i][np.isfinite(Z[0][i])][0]/pc[i]-1)<.6: s,g,st=sim(Z[0][i],Z[1][i],Z[2][i],Z[3][i],a[i],5,True); o.append((days[i],nme,rv[i],s,g,st))
    return pd.DataFrame(o,columns="d t rv s g st".split())
if __name__=="__main__":
    if "ours" in sys.argv: T=ours(); T.to_pickle("/tmp/ours.pkl"); judge(T[T.d>="2021"],5,"B) our stocks, top 5 a day",[("2021","2022"),("2023","2024"),("2025","2026")]); judge(T[T.d>="2021"],3,"   top 3",[("2021","2022"),("2023","2024"),("2025","2026")])
    if "broad" in sys.argv:
        for st in (True,False): T=broad(st); T.to_pickle(f"/tmp/broad{int(st)}.pkl"); print(T.d.min(),T.d.max(),"candidates",len(T),"names",T.t.nunique()); judge(T,20,"A) 1,500 stocks, top 20, "+("stop counted in the entry bar" if st else "stop ignored in the entry bar (too kind)"))
