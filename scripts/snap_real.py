import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from snap_combo import *
def real(t,dec=386,fill=388,m0=329,thx=.05,ex=1,cost=3e-4,G=None):
    d,op,F,NX,vw=G or GR[t]; cl=F[:,-1]; pc=np.r_[np.nan,cl[:-1]]; mv=F[:,m0]/pc-1; late=F[:,dec]/NX[:,m0]-1; nx=np.r_[NX[1:,ex]/F[:-1,fill]-1,np.nan]; ok=(np.abs(mv)>=thx)&(np.abs(mv)<.35)&(late!=0)&(np.r_[(d[1:]-d[:-1]).days,99]<=5)&(np.abs(nx)<.5); s=-np.sign(late); return pd.Series(np.where(ok,s*nx-2*cost,np.nan),index=d),pd.Series(np.where(ok,s,np.nan),index=d)
def basket(T,**k):
    P=pd.DataFrame({t:real(t,**k)[0] for t in T}); w=np.minimum(.25,1/P.notna().sum(axis=1).replace(0,np.nan)); return P,(P.mul(w,axis=0)).sum(axis=1).shift(1).fillna(0)
if __name__=="__main__":
    for nm,T,k in (("ALL 13",ALL,{}),("used before",OLD,{}),("FRESH",NEW,{}),("control",CTL,{}),("ALL decide 15:55 fill 15:57",ALL,dict(dec=384,fill=386)),("ALL decide 15:50 fill 15:52",ALL,dict(dec=379,fill=381)),("ALL out 09:45",ALL,dict(ex=15)),("ALL cost 8bp",ALL,dict(cost=8e-4)),("ALL 4%",ALL,dict(thx=.04)),("ALL 6%",ALL,dict(thx=.06))):
        for t in T: GR.setdefault(t,None) or GR.__setitem__(t,grid(t+"ususd"))
        rep(nm,basket(T,**k)[0])
    P,q=basket(ALL); T2=pd.read_pickle("/tmp/two.pkl"); ix=T2["2023":].index; b=q.reindex(ix).fillna(0); print("link",round(b.corr(T2[ix]),2)); L=pd.DataFrame({t:real(t)[1] for t in ALL}); w=np.minimum(.25,1/L.notna().sum(axis=1).replace(0,np.nan)); lng=(L.clip(lower=0).mul(w,axis=0)).sum(axis=1).shift(1).reindex(ix).fillna(0); money("snapback alone",b)
    sh=lambda z:z.mean()/z.std()*np.sqrt(252); B3=(lambda d3:d3)(None)
    for h in (0,.5,1.): c=(1+T2[ix])*(1+h*b-h*lng*(FF.reindex(ix,method="ffill")+.015)/252)-1; money(f"Two Shifts + snapback x{h}",c); print("    per-risk 24/25/26",[round(float(sh(c[str(y)])),2) for y in (2024,2025,2026)])
    x=P["2023":].stack().dropna(); print("trades",len(x),"worst stock trade %.0f%%, best %.0f%%"%(x.min()*100,x.max()*100),"nights traded a year %.0f"%(b.ne(0).sum()/4))
    z=P.mean(axis=1).dropna()["2023":]; srt=z.sort_values(ascending=False); print("without the 10 best nights: %+.1f bp"%(srt[10:].mean()*1e4))
