"""F1 and F2 of reports/flow_math_prereg.md"""
import sys, os, glob
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, numba as nb
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); COINS="BTC ETH SOL XRP DOGE".split(); WN=(1,5,15,60,240)
tt=lambda x:x.mean()/x.std()*len(x)**.5 if len(x)>5 and x.std()>0 else np.nan
def load(k,s,t0,n):
    x=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{R}/fd/{k}_{s}_*.parquet"))]); i=x.t.values-t0; ok=(i>=0)&(i<n); c=np.full(n,np.nan); f=np.zeros(n); v=np.zeros(n); c[i[ok]],f[i[ok]],v[i[ok]]=x.c.values[ok],x.f.values[ok],x.v.values[ok]; c=pd.Series(c).ffill(limit=30).values; m=pd.Series(v).rolling(1440).mean().shift(1).values; return np.log(c),np.where(m>0,f/m,0.)
def roll(x,w): cs=np.r_[0.,np.cumsum(np.nan_to_num(x))]; o=np.full(len(x),np.nan); o[w-1:]=cs[w:]-cs[:-w]; return o
def scale(x,step=1):  # normal size from the past 30 days, sampled
    s=pd.Series(x); return np.clip(np.nan_to_num((s/s.rolling(43200,min_periods=10000).std().shift(1)).values),-6,6).astype("float32")
@nb.njit
def trade(p,lp,h,th,cost):
    n=len(p); T=[];G=[];S=[]; free=0
    for t in range(n-h-2):
        if t<free or not (p[t]==p[t]): continue
        if abs(p[t])>th:
            s=1. if p[t]>0 else -1.; g=lp[t+1+h]-lp[t+1]
            if g==g: T.append(t);G.append(s*g-cost);S.append(s);free=t+1+h
    return np.array(T),np.array(G),np.array(S)
def ridge(X,y,mon,months,train,step,lam=1e-3):
    """monthly refit on the past `train` months, sampled every `step` rows"""
    K=X.shape[1]; XX={};XY={}; idx=np.arange(0,len(y),step); ok=idx[np.isfinite(y[idx])]; mk=mon[ok]
    for m in np.unique(mk): j=ok[mk==m][:-1] if len(ok) else ok; A=X[j].astype(float); XX[m]=A.T@A; XY[m]=A.T@y[j]
    p=np.full(len(y),np.nan); B={}
    for m in months:
        tr=[k for k in range(m-train,m) if k in XX]
        if len(tr)<train*.8: continue
        A=sum(XX[k] for k in tr); b=sum(XY[k] for k in tr); n=A.trace()/K; B[m]=np.linalg.solve(A+lam*n*np.eye(K)*10,b); s=mon==m; p[s]=X[s]@B[m]
    return p,B
def F1():
    t0=int(pd.Timestamp("2021-01-01").timestamp()//60); n=int(pd.Timestamp("2026-12-28").timestamp()//60)-t0; ts=pd.to_datetime((t0+np.arange(n)).astype("int64")*60,unit="s"); mon=np.asarray((ts.year-2021)*12+ts.month-1); yr=np.asarray(ts.year); day=np.asarray((t0+np.arange(n))//1440)
    P,F={},{}
    for s in COINS: P[s],F[s]=load("perp",s,t0,n)
    _,F["BTCspot"]=load("spot","BTC",t0,n); r={s:np.diff(P[s],prepend=np.nan) for s in COINS}; r={s:np.clip(np.nan_to_num(v),-.05,.05) for s,v in r.items()}
    print("A MEASURE: bp per 1 normal burst, last return held fixed. columns next 1,5,15,60,240 min | placebo past 5 min")
    for s in COINS:
        for src in ([s] if s=="BTC" else [s,"BTC"]):
            f=scale(roll(F[src],1)); x=scale(roll(r[s],1))
            for a,b in ((2021,2022),(2023,2024),(2025,2025),(2026,2026)):
                o=[]
                for h in WN:
                    y=np.r_[P[s][1+h:]-P[s][1:-h],np.full(1+h,np.nan)]*1e4; k=np.where((yr>=a)&(yr<=b)&np.isfinite(y))[0][::max(1,h//3)]; X=np.c_[f[k],x[k]].astype(float); b_,*_=np.linalg.lstsq(X,y[k],rcond=None); e=y[k]-X@b_; se=(e.var()*np.linalg.inv(X.T@X)[0,0]*(1 if h<=3 else 3))**.5; o.append(f"{b_[0]:+.2f}({b_[0]/se:+.0f})")
                y=np.r_[np.full(6,np.nan),(P[s][5:-1]-P[s][:-6])]*1e4; k=np.where((yr>=a)&(yr<=b)&np.isfinite(y))[0]; pb=(f[k]*y[k]).sum()/(f[k]**2).sum(); same=(f[k]*r[s][k]*1e4).sum()/(f[k]**2).sum()
                print(f"  {src:4s}->{s:4s} {a}-{b%100}: "+" ".join(o)+f" | same minute {same:+.2f} past {pb:+.2f}")
    print("\nB TRADE"); res={}; preds={}
    S={("f",k,w):scale(roll(F[k],w)) for k in COINS+["BTCspot"] for w in WN}; S.update({("r",k,w):scale(roll(r[k],w)) for k in COINS for w in WN})
    for fl in (True,False):
        for s in COINS:
            keys=[("r",k,w) for k in dict.fromkeys([s,"BTC"]) for w in WN]+([("f",k,w) for k in dict.fromkeys([s,"BTC","ETH","BTCspot"]) for w in WN] if fl else []); X=np.stack([S[k] for k in keys],1)
            for h in (15,60,240):
                y=np.clip(np.r_[P[s][1+h:]-P[s][1:-h],np.full(1+h,np.nan)],-.1,.1); 
                # drop the last h minutes of each month from fitting so nothing leaks into the traded month
                last=np.r_[mon[1+h:],np.full(1+h,99)]!=mon; y2=np.where(last,np.nan,y); p,_=ridge(X,y2,mon,range(12,72),12,3); preds[fl,s,h]=p.astype("float32"); 
                for a in (2025,2026):
                    k=(yr==a)&np.isfinite(p)&np.isfinite(y); res["ic",fl,s,h,a]=np.corrcoef(p[k][::h],y[k][::h])[0,1]
            del X
    def book(fl,h,k,cost,coins=COINS):
        o=[]
        for s in coins: T,G,D=trade(preds[fl,s,h].astype(float),P[s],h,k*cost,cost); o.append(pd.DataFrame(dict(s=s,y=yr[T],d=day[T],g=G,side=D)))
        return pd.concat(o)
    C=8e-4; f={}
    for h in (15,60,240):
        for k in (1,1.5,2): b=book(True,h,k,C); z=b[b.y<=2024]; dd=z.groupby("d").g.sum(); f[h,k]=tt(dd) if len(z)>100 else -9; print(f"  hold {h:3d}m k {k}: 2022-24 trades {len(z):5d} avg {z.g.mean()*1e4:+6.1f} bp t {f[h,k]:+.1f}")
    h,k=max(f,key=f.get); print("  picked",h,k)
    for fl in (True,False):
        for c in (8e-4,4e-4):
            b=book(fl,h,k,c); print("  with flow" if fl else "  prices only",f"round trip {c*1e4:.0f} bp:"," | ".join(f"{a} n {len(z)} avg {z.g.mean()*1e4:+.1f} bp t {tt(z.groupby('d').g.sum()):+.1f} long {z[z.side>0].g.mean()*1e4:+.0f} short {z[z.side<0].g.mean()*1e4:+.0f}" for a in (2022,2023,2024,2025,2026) for z in [b[b.y==a]]))
    b=book(True,h,k,C); print("  by coin 2025-26:",{s:(len(z),round(z.g.mean()*1e4,1)) for s in COINS for z in [b[(b.s==s)&(b.y>=2025)]]}); print("  forecast link with outcome 2025/2026, flow vs prices:",{(s,h_):tuple(round(res['ic',fl,s,h_,a],3) for fl in (True,False) for a in (2025,2026)) for s in COINS for h_ in (15,60,240)})
    pd.to_pickle((preds,h,k),"/tmp/flowp.pkl")
def F2():
    from noise_area import grid; import dayclock as dc
    base=grid("usatechidxusd"); d0=base[0]; q=grid("qqqususd"); ix=d0.intersection(q[0]); ix=ix[ix>="2017-02-01"]; mk={"NDX":base,"SPX":grid("usa500idxusd"),"TLT":grid("tltususd"),"IWM":grid("iwmususd"),"XAU":grid("xauusd",f"{R}/data/gold"),"XAG":grid("xagusd"),"OIL":grid("lightcmdusd"),"DAX":grid("deuidxeur"),"JPN":grid("jpnidxjpy")}; steps=np.arange(29,361,5); W=(5,15,30,60,240); cols=[]; n=len(ix)
    for k,G in mk.items():
        g=G[0].get_indexer(ix); L=np.log(np.where((g>=0)[:,None],G[2][g],np.nan)); pc=np.r_[np.full((1,390),np.nan),L[:-1]]; both=np.c_[pc,L]
        for w in W: x=both[:,390+steps]-both[:,390+steps-w]; cols.append(x)
        cols.append(L[:,steps]-np.log(np.where(g>=0,G[1][g],np.nan))[:,None])
    b=dc.crypto("BTC"); t=pd.DatetimeIndex(np.repeat(ix.values,len(steps))).tz_localize("America/New_York")+pd.to_timedelta(np.tile(570+steps+1,n),unit="m"); lb=np.log(b.values)
    j=b.index.searchsorted(t); 
    for w in (15,60,240): i2=b.index.searchsorted(t-pd.Timedelta(minutes=w)); cols.append((lb[np.minimum(j,len(b)-1)]-lb[np.minimum(i2,len(b)-1)]).reshape(n,-1))
    X=np.stack([c.reshape(-1) for c in cols],1); sd=pd.DataFrame(X).rolling(66*60,min_periods=66*20).std().shift(66).values; X=np.clip(np.nan_to_num(X/sd),-6,6); g=q[0].get_indexer(ix); F,NX=q[2][g],q[3][g]; mon=np.repeat((ix.year-2017)*12+ix.month-1,len(steps)).values; yr=np.repeat(ix.year.values,len(steps)); two=pd.read_pickle("/tmp/two.pkl"); two=two if isinstance(two,pd.Series) else two.iloc[:,0]; O={}
    for h in (15,30,60):
        e=np.minimum(steps+1+h,388); y=(NX[:,e]/NX[:,steps+1]-1).reshape(-1); p,_=ridge(X,y,mon,range(24,120),24,1); O[h]=(p.reshape(n,-1),y.reshape(n,-1)); print(f"F2 hold {h}: link of forecast with outcome by year",{int(a):round(np.corrcoef(p[k],y[k])[0,1],3) for a in range(2019,2027) for k in [(yr==a)&np.isfinite(p)]})
    def bk(h,k,c=1e-4):
        p,y=O[h]; T=[]
        for i in range(n):
            free=0
            for a,s in enumerate(steps):
                if s<free or not np.isfinite(p[i,a]) or abs(p[i,a])<k*c: continue
                T.append((ix[i],np.sign(p[i,a])*y[i,a]-c,np.sign(p[i,a]))); free=s+1+h
        return pd.DataFrame(T,columns=["d","g","s"])
    f={}
    for h in O:
        for k in (1,2,4): z=bk(h,k); z=z[z.d<"2024"]; f[h,k]=tt(z.groupby("d").g.sum()); print(f"   hold {h} k {k}: 2019-23 n {len(z)} avg {z.g.mean()*1e4:+.2f} bp t {f[h,k]:+.1f}")
    h,k=max(f,key=f.get); z=bk(h,k); D=z.groupby("d").g.sum(); print("   picked",h,k," | ".join(f"{a} n {len(q_)} avg {q_.g.mean()*1e4:+.2f} bp t {tt(D[str(a)]):+.1f} sum {D[str(a)].sum()*100:+.1f}%" for a in (2024,2025,2026) for q_ in [z[z.d.dt.year==a]])); x=D["2024":]; print("   2024-26 t %.1f, link with Two Shifts %.2f"%(tt(x),x.reindex(two["2024":].index).fillna(0).corr(two["2024":])))
def F3():
    C,Fl,V={},{},{}
    for s in COINS:
        x=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{R}/fd/perp_{s}_*.parquet"))]); d=pd.to_datetime((x.t.values//1440).astype("int64"),unit="D"); g=x.groupby(d); C[s],Fl[s],V[s]=g.c.last(),g.f.sum(),g.v.sum()
    C,Fl,V=map(pd.DataFrame,(C,Fl,V)); r=np.log(C).diff(); f=Fl/V.rolling(30).mean().shift(1); vol=r.rolling(30).std()*365**.5; X={}
    for w in (1,3,7):
        a=f.rolling(w).sum(); b=r.rolling(w).sum(); be=a.rolling(180,min_periods=90).cov(b)/b.rolling(180,min_periods=90).var(); e=a-a.rolling(180,min_periods=90).mean()-be*b; z=(e/e.rolling(180,min_periods=90).std()).clip(-2,2)
        for h in (1,3,7):
            p=(z/2*(.2/vol)).rolling(h).mean(); p=p.div(np.maximum(p.abs().sum(axis=1),1),axis=0); X[w,h]=((p.shift(1)*(np.exp(r)-1)).sum(axis=1),p.shift(1).diff().abs().sum(axis=1)*4e-4)
    f_={}
    for k,(g,c) in X.items():
        for sg in (1,-1): f_[k+(sg,)]=tt((sg*g-c)["2021-07":"2023"])
    k=max(f_,key=f_.get); print("F3 pick years t",{a:round(b,1) for a,b in f_.items()},"picked",k); g,c=X[k[:2]]; x=k[2]*g-c; print("   "," | ".join(f"{y} {((1+x[y]).prod()-1)*100:+.1f}% t {tt(x[y]):+.1f}" for y in ("2022","2023","2024","2025","2026")),"| 2024-26 t %.1f"%tt(x["2024":]))
if __name__=="__main__":
    for a in sys.argv[1:]: globals()[a]()
