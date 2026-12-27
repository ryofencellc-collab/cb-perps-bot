import sys, os, itertools
sys.path.insert(0, os.path.dirname(__file__))
from snap_real import *
sh=lambda z:z.mean()/z.std()*np.sqrt(252); tt=lambda z:z.mean()/z.std()*np.sqrt(len(z))
def tscores():
    T={}
    for f in ("/tmp/new.pkl","/tmp/stockbooks.pkl"):
        X=pd.read_pickle(f); X=X if isinstance(X,dict) else {k:X[k] for k in X}
        for k,s in X.items():
            if k in("SPY","ALL members equal"): continue
            s=s["2016":].dropna(); T[k]=tt(s)
    X=pd.read_pickle("/tmp/daily.pkl"); [T.__setitem__(a[0]+k,tt(X[a][k])) for a in X if a[1]==.5 for k in X[a]]
    import printers2026 as pr
    for k,(q,W) in pr.build().items(): a=W.abs().sum(axis=1).ne(0).idxmax(); T[k]=tt((q[a:]-pr.FF/252).dropna().iloc[3:])
    return pd.Series(T).dropna()
def fit(t):
    best=None
    for mu in np.arange(-3,2,.05):
        for tau in np.arange(0.05,6,.05):
            v=1+tau**2; l=-.5*(np.log(v)*len(t)+((t-mu)**2).sum()/v)
            if best is None or l>best[0]: best=(l,mu,tau)
    return best[1:]
shr=lambda t,mu,tau:max(0.,((t*tau**2+mu)/(1+tau**2))/t) if t>0 else 0.
A=[(a,b,c) for a in np.arange(0,2.01,.25) for b in np.arange(0,2.01,.25) for c in np.arange(0,1.51,.25) if b+c<=2.0 and a+b+c>0]
def solve(X,mean,rf,n=4000,seed=7,lim=.05,ddl=.25):
    """X: joint days (D,N,S) ; mean: believed daily average of each; returns table"""
    r=np.random.default_rng(seed); Z=(X-X.mean()+mean).values; I=np.array([np.concatenate([np.arange(s,s+10) for s in r.integers(0,len(Z)-10,26)])[:252] for _ in range(n)]); out=[]
    for a,b,c in A:
        x=a*Z[:,0]+b*Z[:,1]+c*Z[:,2]-max(b+.5*c-1,0)*(rf+.015)/252; e=np.cumprod(1+x[I],1); pk=np.maximum.accumulate(np.c_[np.ones(n),e],1)[:,1:]; dd=(e/pk-1).min(1); out.append((a,b,c,np.median(e[:,-1]),np.quantile(e[:,-1],.05),(e[:,-1]<1).mean(),(dd<-ddl).mean(),np.median(dd)))
    T=pd.DataFrame(out,columns="day night snap mid bad lose p25 dip".split()); ok=T[T.p25<=lim]; return T,ok.loc[ok.mid.idxmax()]
if __name__=="__main__":
    t=tscores(); mu,tau=fit(t); print(f"Step 1: {len(t)} ideas, average t {t.mean():+.2f}, spread {t.std():.2f}; fit mu {mu:+.2f} tau {tau:.2f}")
    P=parts("qqqususd")["2017-03":]; Sp=basket(ALL)[1]; SB=pd.Series(0.,index=P.index); SB=Sp.reindex(P.index).fillna(0); X=pd.DataFrame(dict(D=P.day,N=P.night,S=SB)); x3=X["2023":]; F2=[u for u in open("/tmp/fresh24.txt").read().split() if os.path.exists(f"{R}/mkt/{u}ususd_m1_2024.csv.gz")]
    for u in F2: GR[u]=grid(u+"ususd")
    r13=basket(ALL)[0]["2023":].mean(axis=1).dropna().mean(); r35=basket(ALL+F2)[0]["2023":].mean(axis=1).dropna().mean(); M={}
    for k,s in (("D",X.D),("N",X.N),("S",x3.S)):
        T_=tt(s); w=shr(T_,mu,tau); alt={"D":X.D["2024-05-10":].mean()/s.mean(),"N":1.,"S":r35/r13}[k]; f=min(w,alt); M[k]=s.mean()*f; print(f"  {k}: tested {s.mean()*1e4:.2f} bp a day, t {T_:.1f}, luck shrink x{w:.2f}, harsher evidence x{alt:.2f} -> believed {M[k]*1e4:.2f} bp (x{f:.2f})")
    m=np.array([M["D"],M["N"],M["S"]]); rf=.0414; print("links",x3.corr().round(2).values.tolist(),"daily swing %",(x3.std()*100).round(2).to_dict())
    cv=x3.cov().values; k=np.linalg.solve(cv,m); print("full Kelly (no limits) day %.1f night %.1f snap %.1f"%tuple(k))
    T,b=solve(x3,m,rf,20000); print("\nStep 2 best sizes:",b.round(3).to_dict()); 
    for q in ((1,1,.5),(1,1,0),(1.5,1.5,.75),(1,1,1),(2,1,1),(.5,.5,.25)):
        z=T[(T.day==q[0])&(T.night==q[1])&(T.snap==q[2])]; 
        if len(z): print("  sizes",q,z.iloc[0,3:].round(3).to_dict())
    print("  best with 1% chance of 25% drop:",T[T.p25<=.01].sort_values("mid").iloc[-1].round(3).to_dict()); print("  best with 10%:",T[T.p25<=.10].sort_values("mid").iloc[-1].round(3).to_dict()); print("  no limit at all:",T.sort_values("mid").iloc[-1].round(3).to_dict())
    T.to_csv(f"{R}/reports/sizing_math.csv",index=False)
    print("\nStep 3"); W=[];Bs=[];Bf=[]
    for y in range(2020,2027):
        h=X[:str(y-1)]; g=[]
        for k in "DNS":
            s=h[k] if k!="S" else h.S["2023":]; g.append(0. if (k=="S" and y<2025) else s.mean()*shr(tt(s),mu,tau)*(.6 if k!="N" else 1.))
        hh=h.copy(); hh["S"]=hh.S if y>=2025 else 0.; hh=hh if y<2025 else hh["2023":]; _,z=solve(hh,np.array(g),rf,3000); c_=z.snap if y>=2025 else 0.; q=X.loc[str(y)]; f=lambda a,b,c:a*q.D+b*q.N+c*q.S-max(b+.5*c-1,0)*(rf+.015)/252; W.append(f(z.day,z.night,c_)); Bs.append(f(1,1,.5 if y>=2025 else 0)); print("  ",y,"sizes",(z.day,z.night,c_),"-> %+.0f%% vs base %+.0f%%"%(((1+W[-1]).prod()-1)*100,((1+Bs[-1]).prod()-1)*100))
    W,Bs=pd.concat(W),pd.concat(Bs); money("math sizes, walk-forward",W); money("base sizes",Bs)
