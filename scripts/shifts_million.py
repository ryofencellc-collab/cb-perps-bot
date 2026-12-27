import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))
from two_shifts import *
from numba import prange
LK=np.array([5,7,10,14,20,30,45,60,90]); MU=np.array([.5,.6,.7,.8,.9,1.,1.1,1.25,1.5,1.75,2.]); FT=np.array([15,30,45,60,90,120]); LT=np.array([150,210,270,330,360]); STP=np.array([15,30,60]); MA=np.array([0,20,50,200])
def prep(inst,cost):
    G=grid(inst); d,op,F,NX,vw=G; n=len(d); T=np.arange(14,361,15); mv=np.abs(F/op[:,None]-1)[:,T]; cs=np.vstack([np.zeros((1,len(T))),np.cumsum(mv,0)]); S=np.full((len(LK),n,len(T)),np.nan)
    for j,k in enumerate(LK): S[j,k:]=(cs[k:n]-cs[:n-k])/k
    cl=F[:,-1]; pc=np.r_[np.nan,cl[:-1]]; c=pd.Series(cl); r=c.pct_change(); sd=r.rolling(14).std().shift(1).values; tr=np.stack([np.zeros(n)]+[np.where(c>c.rolling(int(k)).mean(),1,-1)*np.where(c.rolling(int(k)).mean().isna(),0,1) for k in MA[1:]]); trp=np.c_[np.zeros(4),tr[:,:-1]]
    hi=np.nanmax(F,1); lo=np.nanmin(F,1); ib=(cl-lo)/np.where(hi>lo,hi-lo,1); vr=(r.rolling(14).std()/r.rolling(250,min_periods=60).std()).shift(1).fillna(1).values; gap=np.r_[99,(d[1:]-d[:-1]).days].astype(float)
    on=NX[:,1]/pc-1-2*cost; up=np.r_[0,np.sign(r.fillna(0).values)[:-1]]; ibp=np.r_[.5,ib[:-1]]; return d,op,pc,F[:,T],NX[:,T],vw[:,T],cl,S,sd,trp,vr,gap,on,up,ibp
def draw(M,seed=9):
    g=np.random.default_rng(seed); c=lambda n:g.integers(0,n,M); return np.column_stack([c(len(LK)),c(len(MU)),c(len(MU)),c(3),c(len(FT)),c(len(LT)),c(3),c(3),np.where(g.random(M)<.5,0,c(4)),np.where(g.random(M)<.6,0,1+c(2)),np.where(g.random(M)<.7,0,1+c(2)), c(4),np.where(g.random(M)<.4,0,1+c(2)),np.where(g.random(M)<.5,0,1+c(4)),c(2),np.where(g.random(M)<.6,0,1)]).astype(np.int32)
@njit(error_model="numpy")
def one(q,op,pc,F,NX,vw,cl,S,sd,tr,vr,gap,on,up,ibp,cost,out):
    lk,mu,ml,vm,ft,lt,st,ex,ma,vf,side,nma,nd,ni,nw,nv=q; U=MU[mu]; L=MU[ml]; f0=FT[ft]//15-1; l0=LT[lt]//15-1; sp=STP[st]//15; n=len(op)
    for i in range(n):
        out[i]=0.
        if not (sd[i]==sd[i] and pc[i]==pc[i]): continue
        v=.02/sd[i]; r=0.
        # night before day i
        if gap[i]<=5 and not (nw==1 and gap[i]>1) and (nma==0 or tr[nma,i]>0) and (nd==0 or (nd==1 and up[i]<0) or (nd==2 and up[i]>0)) and (ni==0 or (ni==1 and ibp[i]<.5) or (ni==2 and ibp[i]>.5) or (ni==3 and ibp[i]<.8) or (ni==4 and ibp[i]>.2)) and (nv==0 or vr[i]<1.3): r+=min(1.,v)*on[i]
        s=S[lk,i]
        if s[0]==s[0] and not (vf==1 and vr[i]<.8) and not (vf==2 and vr[i]>1.3):
            lev=min(2.,v); p=0; last=0.; e=1.; mx=max(op[i],pc[i]); mn=min(op[i],pc[i]); okl=side!=2 and (ma==0 or tr[ma,i]>=0); oks=side!=1 and (ma==0 or tr[ma,i]<=0)
            for t in range(f0,24,sp):
                c=F[i,t]; hi=mx*(1+U*s[t]); lo=mn*(1-L*s[t]); w=p; aw=c>vw[i,t]
                if p==1 and ((ex==0 and c<=hi) or (vm!=2 and ex<2 and not aw)): w=0
                if p==-1 and ((ex==0 and c>=lo) or (vm!=2 and ex<2 and aw)): w=0
                if t<=l0:
                    if c>hi and okl and (vm!=0 or aw): w=1
                    elif c<lo and oks and (vm!=0 or not aw): w=-1
                if w!=p:
                    x=NX[i,t]
                    if p!=0: e*=1+p*lev*(x/last-1)
                    e*=1-abs(w-p)*lev*cost; p=w; last=x
            if p!=0: e*=(1+p*lev*(cl[i]/last-1))*(1-lev*cost)
            r=(1+r)*e-1
        out[i]=r
@njit(parallel=True,error_model="numpy")
def grid_(Q,yr,ny,a):
    M=len(Q); A=np.zeros((M,ny),np.float32); B=np.zeros((M,ny),np.float32)
    for m in prange(M):
        o=np.zeros(len(yr)); one(Q[m],*a,o)
        for i in range(len(yr)): A[m,yr[i]]+=o[i]; B[m,yr[i]]+=o[i]*o[i]
    return A,B
def rep(nm,s):
    e=(1+s).cumprod(); w=(1+s).resample("W-FRI").prod()-1; k=.16/(s.std()*np.sqrt(252)); print(f"  {nm:30s} per-risk {s.mean()/s.std()*np.sqrt(252):+.2f} ROI {((1+s).prod()**(252/len(s))-1)*100:5.1f}% drop {(e/e.cummax()-1).min()*100:.0f}% avg week ${w.mean()*1e4:.0f} weeks up {(w>0).mean()*100:.0f}% | at 16% swings: avg week ${w.mean()*1e4*k:.0f}")
if __name__=="__main__":
    M=int(sys.argv[1]); cost=.5e-4; t0=time.time(); Z=prep("usatechidxusd",cost); d=Z[0]; a=Z[1:]+(cost,); k=d>="2015-06-01"; Y=np.unique(d.year); yr=np.searchsorted(Y,d.year.values).astype(np.int64); Q=draw(M); A,B=grid_(Q,yr,len(Y),a); N=np.bincount(yr).astype(float); print("ran",M,"in",round(time.time()-t0),"s")
    def ser(ids): o=np.zeros(len(d)); s=np.zeros(len(d)); [ (one(Q[i],*a,o), s.__iadd__(o)) for i in ids]; return pd.Series(s/len(ids),index=d)
    P=parts("usatechidxusd"); base=((1+P.day)*(1+P.night)-1); fz=np.array([[3,5,5,0,1,4,1,0,0,0,0,0,0,0,0,0]],np.int32); o=np.zeros(len(d)); one(fz[0],*a,o); z=pd.Series(o,index=d).reindex(base.index); print("frozen rule rebuilt: link %.4f, biggest daily gap %.1e"%(z.corr(base),(z-base).abs().max()))
    sc=lambda sel:(lambda n,m:m/np.sqrt(np.maximum(B[:,sel].sum(1)/n-m*m,1e-12))*np.sqrt(252))(N[sel].sum(),A[:,sel].sum(1)/N[sel].sum()); e1=(Y<=2020); e2=Y>=2021; s1,s2=sc(e1),sc(e2); bs=lambda x:x.mean()/x.std()*np.sqrt(252); b1,b2=bs(base[:"2020"]),bs(base["2021":]); rk=lambda x:np.argsort(np.argsort(x))
    print(f"frozen {b1:.2f} / {b2:.2f}; versions middle {np.median(s1):.2f}/{np.median(s2):.2f}, best {s1.max():.2f}/{s2.max():.2f}; beat frozen: early {(s1>b1).mean()*100:.1f}%, late {(s2>b2).mean()*100:.1f}%, both {((s1>b1)&(s2>b2)).mean()*100:.2f}%; rank link {np.corrcoef(rk(s1),rk(s2))[0,1]:.2f}")
    for nm,s,lo,hi in (("1. picked 2015-2020, judged 2021-2026",s1,"2021",None),("2. picked 2021-2026, judged 2015-2020",s2,None,"2020")):
        q=np.argsort(-s); print(nm); rep("frozen rule",base[lo:hi]); rep("best single",ser(q[:1])[lo:hi]); rep("best 1,000 averaged",ser(q[:1000])[lo:hi].iloc[40:] if lo is None else ser(q[:1000])[lo:hi])
    W=[]; 
    for y in range(2018,2027): s=sc(Y<y); W.append(ser(np.argpartition(-s,1000)[:1000])[str(y)])
    W=pd.concat(W); print("3. re-picked every January, 2018-2026"); rep("frozen rule",base["2018":]); rep("best 1,000 re-picked",W); y=lambda s:((1+s).groupby(s.index.year).prod()-1).mul(100).round(0).astype(int).to_dict(); print("   frozen",y(base["2018":])); print("   repick",y(W))
    names=["look","up band","low band","vwap use","first","last","every","exit","day trend","day vol","side","night trend","night after","night close spot","night weekend skip","night calm only"]; print("knobs, average per-risk early/late:"); [print("  ",nm,{int(u):f"{s1[Q[:,j]==u].mean():.2f}/{s2[Q[:,j]==u].mean():.2f}" for u in np.unique(Q[:,j])}) for j,nm in enumerate(names)]
    W.to_pickle("/tmp/repick.pkl"); print("total",round(time.time()-t0),"s")
