import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from sizing_math import *
def load():
    t=tscores(); mu,tau=fit(t); P=parts("qqqususd")["2017-03":]; SB=basket(ALL)[1].reindex(P.index).fillna(0); return pd.DataFrame(dict(D=P.day,N=P.night,S=SB)),mu,tau
X,mu,tau=load(); x3=X["2023":]; m=np.array([4.04,3.93,6.73])*1e-4; se=np.array([X.D.std()/np.sqrt(len(X)),X.N.std()/np.sqrt(len(X)),2*x3.S.std()/np.sqrt(len(x3))])*tau/np.sqrt(1+tau**2); rf=.0414; n=20000; r=np.random.default_rng(11)
print("believed bp",m*1e4,"doubt (1 sd) bp",(se*1e4).round(2),"chance true edge is zero or less:",[f"{v:.0%}" for v in [__import__('statistics').NormalDist().cdf(-a/b) for a,b in zip(m,se)]])
Z=(x3-x3.mean()).values; I=np.array([np.concatenate([np.arange(s,s+10) for s in r.integers(0,len(Z)-10,26)])[:252] for _ in range(n)]); E=m+se*r.standard_normal((n,3)); out=[]; W={}
def sim(a,b,c,cost=0.): x=(a*Z[:,0]+b*Z[:,1]+c*Z[:,2])[I]+(E@np.array([a,b,c]))[:,None]-max(b+.5*c-1,0)*(rf+.015)/252; e=np.cumprod(1+x,1); pk=np.maximum.accumulate(np.c_[np.ones(n),e],1)[:,1:]; return x,e,(e/pk-1).min(1)
for a,b,c in A: x,e,dd=sim(a,b,c); f=e[:,-1]; out.append((a,b,c,np.median(f),np.quantile(f,.05),(f<1).mean(),(dd<-.25).mean(),np.median(dd),x.mean()*5e4))
T=pd.DataFrame(out,columns="day night snap mid bad lose p25 dip week".split()); best=T[T.p25<=.05].sort_values("mid").iloc[-1]; pd.set_option("display.width",200)
print("FINAL best sizes (5% chance of -25%):"); print(T[T.p25<=.05].sort_values("mid").tail(5).round(3).to_string()); print("compare:"); print(T[[(tuple(q) in {(1,1,0),(1,1,.5),(1,1,1),(1.5,1.5,.75),(.5,.5,.25),(1,.5,1)}) for q in T[["day","night","snap"]].values]].round(3).to_string()); print("at 1%:"); print(T[T.p25<=.01].sort_values("mid").tail(1).round(3).to_string())
def draw(q,label):
    x,_,_=sim(*q); lo=0;hi=600
    for _ in range(18):
        w=(lo+hi)/2; v=np.full(n,1e4)
        for d in range(252): v=v*(1+x[:,d])-(w if d%5==4 else 0)
        if (v<1e4*.9).mean()<=.10: lo=w
        else: hi=w
    print(f"{label}: weekly withdrawal with 90% odds of still having $9,000+ after a year: ${lo:.0f}")
draw(tuple(best[["day","night","snap"]]),"best sizes"); draw((1,1,.5),"base sizes"); wk=best.week; print("average week best sizes $%.0f; account needed for $500 a week: $%.0f; for $100 a week: $%.0f"%(wk,1e4*500/wk,1e4*100/wk)); b=T[(T.day==1)&(T.night==1)&(T.snap==.5)].iloc[0]; print("base sizes average week $%.0f"%b.week)
# time to know: days until live data can tell the edge from zero
for nm,q in (("base sizes",(1,1,.5)),("best",tuple(best[["day","night","snap"]]))): mu_=(m*np.array(q)).sum(); s_=(x3*np.array(q)).sum(axis=1).std(); print(nm,"per-risk %.2f, trading days to be 95%% sure it beats zero: %.0f"%(mu_/s_*np.sqrt(252),(1.645*s_/mu_)**2),"| chance 60 days end up positive %.0f%%"%(100*__import__('statistics').NormalDist().cdf(mu_*60/(s_*np.sqrt(60)))))
