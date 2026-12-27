import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from two_shifts import *
from noise_area import _loop
WM={"Germany":("deuidxeur","Europe/Berlin",540,510),"UK":("gbridxgbp","Europe/London",480,510),"France":("fraidxeur","Europe/Paris",540,510),"Euro 50":("eusidxeur","Europe/Berlin",540,510),"Japan":("jpnidxjpy","Asia/Tokyo",540,360),"Hong Kong":("hkgidxhkd","Asia/Hong_Kong",570,390),"Australia":("ausidxaud","Australia/Sydney",600,360),"China A50":("chiidxusd","Asia/Shanghai",570,330)}
@njit
def loopN(op,F,NX,vw,sig,pc,sd,cost,tv,cap,T):
    n=len(op); out=np.full(n,np.nan)
    for i in range(n):
        if not (sig[i,30]==sig[i,30] and sd[i]==sd[i] and pc[i]==pc[i] and sd[i]>0): continue
        lev=min(cap,tv/sd[i]); eq=1.; pos=0.; last=1.
        for t in range(29,T-29,30):
            c=F[i,t]; up=max(op[i],pc[i])*(1+sig[i,t]); lo=min(op[i],pc[i])*(1-sig[i,t]); w=0.
            if c>max(up,vw[i,t]): w=lev
            elif c<min(lo,vw[i,t]): w=-lev
            if w!=pos:
                p=NX[i,t]
                if pos!=0: eq*=1+pos*(p/last-1)
                eq*=1-abs(w-pos)*cost; pos=w; last=p
        if pos!=0: eq*=(1+pos*(F[i,T-1]/last-1))*(1-abs(pos)*cost)
        out[i]=eq-1
    return out
def one_market(inst,tz,o0,T):
    m=gold.load_m1(data_dir=f"{R}/mkt",pattern=f"{inst}_m1_*.csv.gz"); et=pd.DatetimeIndex(m.utc).tz_convert(tz).tz_localize(None); mi=et.hour*60+et.minute-o0; k=(mi>=0)&(mi<T); m=m[k]; mi=mi[k]; d=et[k].normalize(); days=pd.DatetimeIndex(np.unique(d)); di=days.get_indexer(d); n=len(days); O,C,P,V=(np.full((n,T),np.nan) for _ in range(4)); O[di,mi]=m.o.values; C[di,mi]=m.c.values; P[di,mi]=(m.h.values+m.l.values+m.c.values)/3; V[di,mi]=m.v.values
    ok=np.isfinite(C[:,:5]).any(1)&np.isfinite(C[:,-30:]).any(1)&(np.isfinite(C).sum(1)>=T*.4)&(days.dayofweek<5); O,C,P,V,days=O[ok],C[ok],P[ok],V[ok],days[ok]; op=np.array([r[np.isfinite(r)][0] for r in O]); F=pd.DataFrame(C).ffill(axis=1).values; F=np.where(np.isfinite(F),F,op[:,None]); NX=np.c_[np.where(np.isfinite(O[:,1:]),O[:,1:],F[:,:-1]),F[:,-1]]; v=np.nan_to_num(V); s=np.cumsum(v,1); vw=np.cumsum(np.nan_to_num(P)*v,1)/np.where(s>0,s,np.nan); vw=np.where(np.isfinite(vw),vw,op[:,None])
    mv=np.abs(F/op[:,None]-1); cs=np.cumsum(np.vstack([np.zeros((1,T)),mv]),0); sg=np.full_like(mv,np.nan); nn=len(mv); sg[14:]=(cs[14:nn]-cs[:nn-14])/14; cl=F[:,-1]; pc=np.r_[np.nan,cl[:-1]]; r=pd.Series(cl).pct_change(); sd=r.rolling(14).std().shift(1).values; gap=np.r_[99,(days[1:]-days[:-1]).days]
    def go(c): dy=loopN(op,F,NX,vw,sg,pc,sd,c,.02,2.,T); lv=np.minimum(1.,.02/sd); ng=np.where(gap<=5,lv*(NX[:,1]/pc-1-2*c),0.); return pd.DataFrame(dict(day=dy,night=ng),index=days).dropna()
    return go
if __name__=="__main__":
    sh=lambda z:z.mean()/z.std()*np.sqrt(252) if len(z)>40 else np.nan; Q=pd.read_pickle("/tmp/two.pkl"); g=one_market("usatechidxusd","America/New_York",570,390)(.5e-4); b=parts("usatechidxusd"); print("engine check on Nasdaq: biggest gap %.1e"%(g.day-b.day).abs().max())
    G={k:one_market(*v) for k,v in WM.items() if os.path.exists(f"{R}/mkt/{v[0]}_m1_2024.csv.gz")}
    for c in (0.,1e-4,2e-4):
        D={k:f(c) for k,f in G.items()}; print(f"\ncost {c*1e4:.0f} bp: per-risk day | night, 15-20 / 21-23 / 24-26"); [print(f"  {k:10s} {x.index[0].date()} "+" | ".join(" / ".join(f"{sh(x[s][a:b]):+.2f}" for a,b in (("2015","2020"),("2021","2023"),("2024","2026"))) for s in ("day","night"))) for k,x in D.items()]
        for s in ("day","night"): B=pd.DataFrame({k:x[s] for k,x in D.items()}).mean(axis=1).fillna(0)["2015-03":]; B=B[B.index.dayofweek<5]; money(f"basket {s}",B); print("     link with Two Shifts %.2f"%B.corr(Q))
