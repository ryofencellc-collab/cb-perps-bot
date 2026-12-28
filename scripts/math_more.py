import sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from math_grade import *
from scipy.optimize import nnls
names=[n for n in E["A"]["D"] if n!=B]; br=E["A"]["b"]
def slow(u,rate=.1,cost=3e-4):
    e=E[u]; g=np.nan_to_num(e["x"]).astype("float32"); D={}
    for n in e["W"]:
        w=e["W"][n]; s=np.zeros_like(w); c=np.zeros(w.shape[1],"float32")
        for t in range(len(w)): c=c+rate*(w[t]-c); s[t]=c
        D[n]=(s*g).sum(1)-np.abs(np.diff(s,axis=0,prepend=0)).sum(1)*cost
    return pd.DataFrame(D,index=e["D"].index)
def part5():
    S={u:slow(u) for u in E}; q=[]
    for n in names:
        o=dict(branch=br[n],method=n)
        for u in S: m=S[u][B]; o[u+" pick"]=alpha(S[u][n]["2009":"2016"].values,m["2009":"2016"].values)[0]; o[u+" judge"]=alpha(S[u][n]["2017":].values,m["2017":].values)[0]; o[u+" 26"]=((1+S[u][n]["2026":]).prod()-1)*100
        q.append(o)
    Q=pd.DataFrame(q); Q["both"]=(Q["A judge"]+Q["B judge"])/2; print("PART 5 slow trading, best 14 of",len(Q)); print(Q.sort_values("both",ascending=False).head(14).round(1).to_string(index=False)); print("positive in judge years on both exams:",((Q["A judge"]>0)&(Q["B judge"]>0)).sum(),"| pass pick>1.5 & judge>3.3:",((Q["A pick"]>1.5)&(Q["A judge"]>3.3)).sum(),"| pi",Q[Q.branch=="Fake"].round(1).values.tolist()); Q.round(3).to_csv(f"{R}/reports/math_exam_slow.csv",index=False)
    real=Q[Q.branch!="Fake"]; t10=real.nlargest(10,"A pick").method.tolist(); print("ten best by pick years:",t10); a=S["A"]["2009":"2016"]; m=a[B]; res=pd.DataFrame({n:a[n]-m*(a[n].cov(m)/m.var()) for n in real.method}); C=res.cov().values; mu=res.mean().values; C=C+np.eye(len(mu))*np.trace(C)/len(mu)*1.0; L=np.linalg.cholesky(C); w,_=nnls(L.T,np.linalg.solve(L,mu)); w/=w.sum(); print("covariance team:",{n:round(v,2) for n,v in zip(real.method,w) if v>.03})
    for u in S:
        D=S[u]; m=D[B]
        for l,y in (("ten best",D[t10].mean(axis=1)),("covariance team",D[real.method.tolist()]@w),("everyone",D[real.method.tolist()].mean(axis=1))):
            f=lambda p,q_:alpha(y[p:q_].values,m[p:q_].values)[0]; k=.10/(y["2009":"2016"].std()*252**.5); e=(1+y["2017":]*k).cumprod(); print(f"  exam {u} {l:16s} pick t {f('2009','2016'):+.1f} judge t {f('2017','2026'):+.1f} | 17-19 {f('2017','2019'):+.1f} 20-22 {f('2020','2022'):+.1f} 23-26 {f('2023','2026'):+.1f} | per risk {sh(y['2017':]):.2f} 2026 {((1+y['2026':]*k).prod()-1)*100:+.1f}% ROI {(e.iloc[-1]**(252/len(e))-1)*100:.1f}% at 10% swings")
    pd.to_pickle((S,t10,w,real.method.tolist()),"/tmp/slow.pkl")
def part2():
    print("\nPART 2 how much of the swings can be forecast, 2017-2026 (share of variation explained: next day / next 21 days)"); P=pd.read_csv(f"{R}/wd/wide.csv.gz",index_col=0,parse_dates=True); import glob, numba as nb
    from scipy.optimize import minimize
    @nb.njit
    def garch(r,a,b,g,w):
        h=np.empty(len(r)); h[0]=r.var()
        for t in range(1,len(r)): h[t]=w+(a+g*(r[t-1]<0))*r[t-1]**2+b*h[t-1]
        return h
    def fit(r,gj):
        v=r.var(); f=lambda p:(lambda a,b,g:1e9 if a<0 or b<0 or a+g<0 or a+b+g/2>.999 else (lambda h:np.log(h).sum()+(r**2/h).sum())(garch(r,a,b,g,v*(1-a-b-g/2))))(p[0],p[1],p[2] if gj else 0.); s=minimize(f,[.08,.88,.02] if gj else [.08,.88],method="Nelder-Mead",options=dict(maxiter=300)).x; return (s[0],s[1],s[2] if gj else 0.)
    vx=pd.read_csv(f"{R}/data/VIX_1d.csv.gz",index_col=0); vx.index=pd.to_datetime(vx.index,utc=True).tz_localize(None).normalize(); vx=vx[[c for c in vx if c.lower().startswith("close")][0]]
    for s in ("QQQ","TLT","GLD","USO"):
        r=P[s].pct_change().dropna()*100; v2=r**2; o={}; o["long-run"]=v2.expanding(250).mean(); o["20-day"]=v2.rolling(20).mean(); o["exponential"]=v2.ewm(alpha=.06).mean()
        for nm,gj in (("GARCH",0),("GJR",1)):
            h=pd.Series(np.nan,index=r.index)
            for y in range(2017,2027): tr=r[:str(y-1)].values; a,b_,g=fit(tr-0,gj); w=tr.var()*(1-a-b_-g/2); H=garch(r.values,a,b_,g,w); nx=np.r_[H[1:],w+(a+g*(r.values[-1]<0))*r.values[-1]**2+b_*H[-1]]; k=r.index.year==y; h[k]=nx[k]
            o[nm]=h
        X=pd.concat([np.log(v2.rolling(k).mean()+1e-4) for k in (2,5,22,66)],axis=1); X["d"]=np.log((v2*(r<0)).rolling(5).mean()+.02); X["c"]=1.; h={1:pd.Series(np.nan,index=r.index),21:pd.Series(np.nan,index=r.index)}
        XV=X.copy(); XV["v"]=np.log(vx.reindex(r.index).ffill()); hv={k:v.copy() for k,v in h.items()}
        for H_ in (1,21):
            y_=np.log(v2[::-1].rolling(H_).mean()[::-1].shift(-1)+.02)
            for y in range(2017,2027):
                for Z,hh in ((X,h),(XV,hv)): t=pd.concat([Z,y_.rename("y")],axis=1)[:str(y-1)].iloc[:-H_].dropna(); b_=np.linalg.lstsq(t.iloc[:,:-1].values,t.y.values,rcond=None)[0]; k=r.index.year==y; hh[H_][k]=Z[k].values@b_
        res={}
        for n,f in list(o.items())+[("HAR",None),("HAR + VIX",None)]:
            z=[]
            for H_ in (1,21): a=np.log(v2[::-1].rolling(H_).mean()[::-1].shift(-1)+.02)["2017":]; p=(h if n=="HAR" else hv)[H_]["2017":] if f is None else np.log(f["2017":]+.02); q=pd.concat([a,p],axis=1).dropna(); z.append(q.corr().iloc[0,1]**2*100)
            res[n]=f"{z[0]:.0f}/{z[1]:.0f}%"
        d=pd.concat([r.shift(-1),r.rolling(5).mean(),r.rolling(60).mean()],axis=1)["2017":].dropna(); print("  ",s,res,"| direction next day from past week: %.2f%%"%(d.corr().iloc[0,1]**2*100))
def part3(block=10):
    print("\nPART 3 betting math: same days, same average bet of 1x, 20,000 years, days drawn in runs of",block); two=pd.read_pickle("/tmp/two.pkl"); two=(two if isinstance(two,pd.Series) else two.iloc[:,0])["2017":].dropna().values; z=two-two.mean()+7.6e-4; n=20000; r=np.random.default_rng(4); I=np.array([np.concatenate([np.arange(s,s+block) for s in r.integers(0,len(z)-block,260//block)])[:252] for _ in range(n)]); X=z[I]; print("   believed edge a day %.2f bp, swing %.2f%%, full Kelly size %.1fx"%(7.6,z.std()*100,7.6e-4/z.var())); vol=pd.Series(two).ewm(span=20).std().shift(1).bfill().values
    def run(rule,avg=1.):
        def go(k):
            e=np.ones(n);pk=e.copy();dd=np.zeros(n);st=dict(l=np.zeros(n),w=np.zeros(n),rest=np.zeros(n)); tot=0.
            for d in range(252):
                b=np.where(e>.05,np.minimum(k*rule(st,d,e,pk),20),0); x=X[:,d]; tot+=b.mean(); e=np.maximum(e*(1+b*x),1e-6); pk=np.maximum(pk,e); dd=np.minimum(dd,e/pk-1); lo=x<0; st["l"]=np.where(lo,st["l"]+1,0); st["w"]=np.where(lo,0,st["w"]+1); st["rest"]=np.where(st["rest"]>0,st["rest"]-1,np.where(e/pk-1<-.10,20,0))
            return e,dd,tot/252
        if avg is None: return go(1.)
        a=go(1.)[2]; return go(avg/a)
    fib=np.array([1,1,2,3,5,8,13,21,34]); o=[]
    for nm,rule,avg in (("Same size every day",lambda s,d,e,p:np.ones(n),1),("Shrink when swings rise",lambda s,d,e,p:.0085/np.maximum(vol[I[:,d]],.003),1),("Martingale: double after a loss",lambda s,d,e,p:2.**np.minimum(s["l"],8),1),("Fibonacci after losses",lambda s,d,e,p:fib[np.minimum(s["l"],8).astype(int)],1),("Add 1 unit after each loss",lambda s,d,e,p:1.+s["l"],1),("Double after a win (max 3)",lambda s,d,e,p:2.**np.minimum(s["w"],3),1),("Stop 20 days after a 10% drop",lambda s,d,e,p:np.where(s["rest"]>0,0.,1.),1),("Bigger when down 10%+",lambda s,d,e,p:np.where(e/p<.9,2.,1.),1),("Kelly: quarter",lambda s,d,e,p:np.full(n,.25*7.6e-4/z.var()),None),("Kelly: half",lambda s,d,e,p:np.full(n,.5*7.6e-4/z.var()),None),("Kelly: full",lambda s,d,e,p:np.full(n,7.6e-4/z.var()),None),("Kelly: double",lambda s,d,e,p:np.full(n,2*7.6e-4/z.var()),None)):
        e,dd,a=run(rule,avg); print(f"   {nm:32s} average bet {a:4.1f}x middle ${1e4*np.median(e):8,.0f} bad year ${1e4*np.quantile(e,.05):7,.0f} losing {(e<1).mean():.0%} down 25% {(dd<-.25).mean():5.1%} down 50% {(dd<-.5).mean():5.1%}")
def part3b(): part3(1)
def part4():
    print("\nPART 4 math applied to Two Shifts"); import math_exam as me; from two_shifts import parts; from noise_area import grid
    pt=parts("qqqususd")["2017-03":]; O=E["A"]; ix=O["D"].index; G={}
    W=O["W"]; sig={n:(np.abs(W[n]).sum(1)>1e-6).astype(float) for n in ("Turbulence (Mahalanobis)","Absorption ratio","Hawkes shock clusters","Extreme value tail index","Topology (persistent holes)")}
    # W[t+2-1] already lags by one extra day; rebuild gauges known at the prior close
    for n,v in sig.items(): G[n]=pd.Series(np.r_[v[1:],1.],index=ix)      # W at t used data to t-2; shift back to data to t-1
    q=pd.read_csv(f"{R}/wd/wide.csv.gz",index_col=0,parse_dates=True).QQQ.pct_change(); s20=q.rolling(20).std(); lr=q.rolling(250).std(); G["Swing targeting"]=(lr/s20).clip(.3,1).shift(1); v=pd.read_csv(f"{R}/data/VIX_1d.csv.gz",index_col=0); v.index=pd.to_datetime(v.index,utc=True).tz_localize(None).normalize(); vx=v[[c for c in v if c.lower().startswith("close")][0]].reindex(q.index).ffill()/100; vp=vx**2-(s20**2*252); G["Volatility premium"]=(vp.rolling(500).rank(pct=True)>.2).astype(float).shift(1)
    z=np.nan_to_num((q/q.ewm(span=60).std().shift(1)).values); h=np.zeros(len(z)); me.hmm(np.clip(z,-6,6),h,1000); H=pd.Series(h,index=q.index); G["Hidden Markov"]=(H.rolling(500).rank(pct=True)>.2).astype(float).shift(1)
    d,op,F,NX,vw=grid("qqqususd"); lr_=np.diff(np.log(F),axis=1); rv=pd.Series(np.nansum(lr_**2,1),index=d); X=pd.concat([np.log(rv.rolling(k).mean()) for k in (1,5,22)],axis=1); X["c"]=1.; y=np.log(rv.shift(-1)); f=pd.Series(np.nan,index=d)
    for i in range(250,len(d),21): t=pd.concat([X,y.rename("y")],axis=1).iloc[max(0,i-1000):i-1].dropna(); b=np.linalg.lstsq(t.iloc[:,:4].values,t.y.values,rcond=None)[0]; f.iloc[i:i+21]=X.iloc[i:i+21].values@b
    vh=np.exp(f/2).shift(1); dr=pd.Series(F[:,-1]/op-1,index=d); v14=pd.Series(np.r_[np.nan,F[1:,-1]/F[:-1,-1]-1],index=d).rolling(14).std().shift(1); k=(v14.rolling(250).mean()/vh.rolling(250).mean()).shift(1); vhs=vh*k; ratio=(np.minimum(2,.02/vhs)/np.minimum(2,.02/v14)).reindex(pt.index); base=(1+pt.day)*(1+pt.night)-1; pr=lambda y:(sh(y[:"2021"]),sh(y["2022":]),y.mean()*5e4)
    b0=pr(base["2018-06":]); print("   as is: per risk 2018-21 %.2f, 2022-26 %.2f, $%.0f a week"%b0)
    for n,g in G.items(): c=g.reindex(pt.index).fillna(1); y=((1+pt.day*c)*(1+pt.night*c)-1)["2018-06":]; a=pr(y); print(f"   {n:28s} {a[0]:.2f} {a[1]:.2f} ${a[2]:.0f} a week, on {c['2018-06':].mean():.0%}","PASS" if a[0]>b0[0] and a[1]>b0[1] and a[2]>.9*b0[2] else "")
    y=((1+pt.day*ratio.fillna(1))*(1+pt.night)-1)["2018-06":]; a=pr(y); print(f"   {'HAR day size':28s} {a[0]:.2f} {a[1]:.2f} ${a[2]:.0f} a week","PASS" if a[0]>b0[0] and a[1]>b0[1] and a[2]>.9*b0[2] else "")
if __name__=="__main__":
    import traceback
    for f in ([globals()[a] for a in sys.argv[1:]] or (part5,part2,part3,lambda:part3(1),part4)):
        try: f()
        except Exception: traceback.print_exc()
