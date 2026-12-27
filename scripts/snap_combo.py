import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from snapback import *
ALL=OLD+NEW; f=pd.read_csv(f"{R}/data/macro/fred_DFF.csv").set_axis(["d","r"],axis=1); FF=(pd.to_numeric(f.r,errors="coerce").set_axis(pd.to_datetime(f.d))/100).ffill().shift(2)
GR={t:grid(t+"ususd") for t in ALL}
def sig(t,thx=.05,m0=329,entry=389,ex=1,cost=2e-4,cap=.35):
    d,op,F,NX,vw=GR[t]; cl=F[:,-1]; pc=np.r_[np.nan,cl[:-1]]; e=F[:,entry]; mv=F[:,m0]/pc-1; nx=np.r_[(NX[1:,ex] if ex>0 else F[1:,0])/e[:-1]-1,np.nan]; late=e/NX[:,m0]-1; ok=(np.abs(mv)>=thx)&(np.abs(mv)<.35)&(late!=0)&(np.r_[(d[1:]-d[:-1]).days,99]<=5); big=ok&(np.abs(nx)>=cap); s=-np.sign(late); return pd.Series(np.where(ok&~big,s*nx-2*cost,np.nan),index=d),pd.Series(np.where(ok,s,np.nan),index=d),int(big["2023" and slice(None)].sum())
def book(**k):
    S={t:sig(t,**k) for t in ALL}; P=pd.DataFrame({t:x[0] for t,x in S.items()}); N=pd.DataFrame({t:x[1] for t,x in S.items()}); n=P.notna().sum(axis=1); w=np.minimum(.25,1/n.replace(0,np.nan)); q=(P.mul(w,axis=0)).sum(axis=1).shift(1).fillna(0); lng=(N.clip(lower=0).mul(w,axis=0)).sum(axis=1).shift(1).fillna(0); return q,lng,sum(x[2] for x in S.values()),P
if __name__=="__main__":
    q,lng,big,P=book(); print("nights dropped for 35%+ jumps, all years:",big); x=P["2023":].stack(); print("trades since 2023",len(x),"worst single %.0f%% best %.0f%%, share with 10%%+ gap %.1f%%"%(x.min()*100,x.max()*100,(x.abs()>.1).mean()*100), "longs %+.0fbp shorts split below")
    N=pd.DataFrame({t:sig(t)[1] for t in ALL})["2023":].stack(); j=pd.concat([x,N],axis=1).dropna(); print("  buy-the-drop side %+.0fbp (n%d), short-the-pop side %+.0fbp (n%d)"%(j[j[1]>0][0].mean()*1e4,(j[1]>0).sum(),j[j[1]<0][0].mean()*1e4,(j[1]<0).sum()))
    for nm,k in (("base",{}),("enter 15:55",dict(entry=384)),("exit 09:45",dict(ex=15)),("exit 10:00",dict(ex=30)),("cost 6bp",dict(cost=6e-4)),("move 4%",dict(thx=.04)),("move 6%",dict(thx=.06)),("move 7%",dict(thx=.07)),("from 14:45",dict(m0=314)),("from 15:10",dict(m0=339))): b=book(**k)[0]; money("snap "+nm,b["2023":])
    T=pd.read_pickle("/tmp/two.pkl"); ix=T["2023":].index; b=q.reindex(ix).fillna(0); print("link with Two Shifts %.2f"%b.corr(T[ix])); sh=lambda z:z.mean()/z.std()*np.sqrt(252)
    for h in (0,.5,1.):
        fin=(h*lng.reindex(ix).fillna(0))*(FF.reindex(ix,method="ffill")+.015)/252; c=(1+T[ix])*(1+h*b-fin)-1; money(f"Two Shifts + snap x{h}",c); print("    per-risk 24/25/26:",[round(sh(c[str(y)]),2) for y in (2024,2025,2026)])
    r=np.random.default_rng(1); z=P["2023":].mean(axis=1).dropna().values; print("random long/short beats it: %.2f%%"%((np.array([(np.abs(0)+(z+4e-4)*r.choice([-1,1],len(z))-4e-4).mean() for _ in range(20000)])>=z.mean()).mean()*100)); ((1+T[ix])*(1+.5*b)-1).to_pickle("/tmp/three2.pkl")
