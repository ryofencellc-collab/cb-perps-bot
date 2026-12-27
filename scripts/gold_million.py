import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__),".."))
import numpy as np, pandas as pd
from numba import njit, prange
from bot.gold_sized import *
ROOT=os.path.join(os.path.dirname(__file__),".."); OLD=os.environ.get("OLDCSV","/tmp/rg/g.csv")
LB=np.unique(np.round(np.geomspace(5,400,36)).astype(int)); SP=np.array([10,15,20,30,45,60,90,130]); TV=np.array([.10,.15,.20,.25,.30,.40]); QP=np.array([0,.5,1.,1.5])
CAP=np.array([1.,1.5,2.]); BAND=np.array([0,.05,.1,.2,.3]); SH=np.array([0,0,.25,.5,1.]); FL=np.array([0,0,.25,.5]); PW=np.array([.5,1.,2.]); DDB=np.array([0,0,.05,.10,.15]); YB=np.array([0,0,60,120,250])
def load():
    p=pd.read_csv(OLD); p=pd.Series(p.price.values,index=pd.to_datetime(p.date)).astype(float).sort_index()[:"2004-11-17"]
    g=pd.read_csv(f"{ROOT}/data/GLD_1d.csv.gz",parse_dates=["date"]).set_index("date").close
    f=lambda s:(lambda d:(pd.to_numeric(d.r,errors="coerce").set_axis(pd.to_datetime(d.d))/100).ffill())(pd.read_csv(f"{ROOT}/data/macro/fred_{s}.csv").set_axis(["d","r"],axis=1))
    return p,g,f("DFF").shift(2),f("DGS10").shift(1)
def prep(c,dff,y10):
    """arrays for one era; all known at the close of day t"""
    n=len(c); r=c.pct_change(); S=np.full((4,len(LB),n),np.nan,np.float32); v0=r.ewm(span=30,min_periods=30).std()
    for j,k in enumerate(LB):
        k=int(k); S[0,j]=np.where(c>c.shift(k),1,-1); m=c.rolling(k).mean(); S[1,j]=np.where(c>m,1,-1)
        b=pd.Series(np.nan,index=c.index); b[c>=c.rolling(k).max()]=1; b[c<=c.rolling(k).min()]=-1; S[2,j]=b.ffill().fillna(0)
        S[3,j]=np.tanh((c/c.shift(k)-1)/(v0*np.sqrt(k))).fillna(0)
    V=np.stack([(r.ewm(span=int(s),min_periods=int(s)).std()*np.sqrt(252)).bfill().values for s in SP]).astype(np.float32)
    hi=(c/c.rolling(60,min_periods=1).max()-1).values.astype(np.float32); y=y10.reindex(c.index,method="ffill"); Y=np.stack([np.zeros(n)]+[(y>y.shift(int(k))).values.astype(float) for k in (60,120,250)]).astype(np.float32)
    cash=(dff.reindex(c.index,method="ffill").values/252).astype(np.float64); return S,V,hi,Y,r.fillna(0).values,cash
def draw(M,seed=5):
    g=np.random.default_rng(seed); nl=g.integers(1,6,M); L=g.integers(0,len(LB),(M,5)); T=g.integers(0,4,(M,1))*np.ones((1,5),int); mix=g.random(M)<.3; T[mix]=g.integers(0,4,(mix.sum(),5))
    I=np.column_stack([nl,L,T,g.integers(0,len(SP),M)]).astype(np.int32); yb=YB[g.integers(0,5,M)]
    F=np.column_stack([TV[g.integers(0,6,M)],QP[g.integers(0,4,M)],CAP[g.integers(0,3,M)],BAND[g.integers(0,5,M)],SH[g.integers(0,5,M)],FL[g.integers(0,4,M)],PW[g.integers(0,3,M)],DDB[g.integers(0,5,M)],np.searchsorted([0,60,120,250],yb)]).astype(np.float64); return I,F
@njit(fastmath=True)
def one(I,F,S,V,hi,Y,r,cash,i0,cost,out):
    nl=I[0]; tv,q,cap,band,sh,fl,pw,ddb,yb=F; w=0.; v=V[I[11]]; y=Y[int(yb)]
    for t in range(i0-1,len(r)-1):
        s=0.
        for j in range(nl): s+=S[I[6+j],I[1+j],t]
        s/=nl; a=abs(s); u=(s+1)/2            # u = share of trends up
        x=u if pw==1 else (u*u if pw==2 else np.sqrt(u))
        if x<fl: x=fl
        if s<0 and sh>0 and fl==0: x=u*(1-sh)+sh*s
        z=1. if q==0 else ((tv/v[t]) if q==1 else (tv/v[t])**q)
        if q==0: z=tv/.16
        x*=min(z,cap)
        if ddb>0 and x>0 and hi[t]<-ddb: x*=.5
        if yb>0 and x>0 and y[t]>0: x*=.5
        turn=abs(x-w)
        if turn>band or (x==0 and w!=0): w=x
        else: turn=0.
        c=cash[t]; ch=1-w; e=w*r[t+1]-cost*turn
        e+=(min(ch,1.)*max(c-.003/252,0.)) if ch>0 else ch*(c+.015/252)
        if w<0: e+=w*.01/252
        out[t+1]=e
@njit(parallel=True)
def grid(I,F,S,V,hi,Y,r,cash,i0,cost,yr,ny):
    M=len(I); A=np.zeros((M,ny),np.float32); B=np.zeros((M,ny),np.float32)
    for m in prange(M):
        o=np.zeros(len(r)); one(I[m],F[m],S,V,hi,Y,r,cash,i0,cost,o)
        for t in range(i0,len(r)): x=o[t]-cash[t]; A[m,yr[t]]+=x; B[m,yr[t]]+=x*x
    return A,B
def score(A,B,N,sel): n=N[sel].sum(); a=A[:,sel].sum(1)/n; return a/np.sqrt(np.maximum(B[:,sel].sum(1)/n-a*a,1e-12))*np.sqrt(252)
def avg(ids,I,F,E,i0,cost=2e-4):
    out=np.zeros(len(E[4]))
    for m in ids: o=np.zeros(len(E[4])); one(I[m],F[m],*E,i0,cost,o); out+=o
    return out/len(ids)
def rep(nm,q,cash,hold,idx):
    x=q-cash; s=x.mean()/x.std()*np.sqrt(252); k=(hold-cash).std()/x.std(); z=cash+k*x; f=lambda u:(np.exp(np.log1p(u).mean()*252)-1)*100; e=np.cumprod(1+q); ez=np.cumprod(1+z); d=lambda e:(e/np.maximum.accumulate(e)-1).min()*100
    print(f"  {nm:46s} per-risk {s:+.2f} | ROI {f(q):5.1f}% drop {d(e):.0f}% | at holding's risk: ROI {f(z):5.1f}% drop {d(ez):.0f}%",flush=True); return s
if __name__=="__main__":
    M=int(sys.argv[1]) if len(sys.argv)>1 else 1000000; p,g,dff,y10=load(); I,F=draw(M); cost=2e-4; i0=402; t0=time.time(); R={}
    for nm,c in (("old",p),("new",g)):
        E=prep(c,dff,y10); y=c.index.year.values; ys=np.unique(y[i0:]); yr=np.searchsorted(ys,y).astype(np.int64); A,B=grid(I,F,*E,i0,cost,yr,len(ys)); N=np.bincount(yr[i0:],minlength=len(ys)).astype(float)
        rate=dff.reindex(c.index,method="ffill"); base=fast(c,rate,target(c),cost=cost).fillna(0).values; hold=fast(c,rate,pd.Series(1.,index=c.index)).fillna(0).values
        R[nm]=dict(E=E,ys=ys,A=A,B=B,N=N,base=base,hold=hold,cash=E[5],idx=c.index); print(nm,ys[0],ys[-1],"done",round(time.time()-t0),"s",flush=True)
    al=np.ones(1,bool); sc={k:score(v["A"],v["B"],v["N"],np.ones(len(v["ys"]),bool)) for k,v in R.items()}
    # engine check: current rule rebuilt inside the kernel
    for k,v in R.items():
        b=v["base"][i0:]; x=b-v["cash"][i0:]; sb=x.mean()/x.std()*np.sqrt(252); hx=(v["hold"]-v["cash"])[i0:]; sh_=hx.mean()/hx.std()*np.sqrt(252)
        print(f"{k}: current rule {sb:+.2f}, holding {sh_:+.2f}; million versions: middle {np.median(sc[k]):+.2f}, best {sc[k].max():+.2f}; {(sc[k]>sh_).mean()*100:.0f}% beat holding, {(sc[k]>sb).mean()*100:.0f}% beat the current rule"); v["sb"]=sb
    rk=lambda a:np.argsort(np.argsort(a)); print("rank link between eras %.2f; beat the current rule in BOTH eras: %.1f%%"%(np.corrcoef(rk(sc["old"]),rk(sc["new"]))[0,1],((sc["old"]>R["old"]["sb"])&(sc["new"]>R["new"]["sb"])).mean()*100))
    for a,b,lab in (("old","new","A. picked 1976-2004, judged 2006-2026"),("new","old","B. picked 2006-2026, judged 1976-2004")):
        v=R[b]; o=np.argsort(-sc[a]); print(lab); S=slice(i0,None); W=lambda z:(z[S],v["cash"][S],v["hold"][S],v["idx"][S])
        rep("holding gold",*W(v["hold"])); rep("current rule",*W(v["base"])); rep("single best of the million",*W(avg(o[:1],I,F,v["E"],i0))); rep("best 1,000 averaged",*W(avg(o[:1000],I,F,v["E"],i0))); print("    top-1,000 average rank in the judged era: top %.0f%%"%((1-rk(sc[b])[o[:1000]].mean()/M)*100))
    # C walk-forward
    Aall=np.hstack([R["old"]["A"],R["new"]["A"]]); Ball=np.hstack([R["old"]["B"],R["new"]["B"]]); Nall=np.r_[R["old"]["N"],R["new"]["N"]]; Y=np.r_[R["old"]["ys"],R["new"]["ys"]]; era=np.r_[np.zeros(len(R["old"]["ys"])),np.ones(len(R["new"]["ys"]))]
    for win,lab in ((99,"all past years"),(10,"last 10 years only"),(3,"last 3 years only")):
        P=[];Q=[];C=[];H=[]
        for y in range(1996,2027):
            j=np.where(Y==y)[0]
            if not len(j): continue
            sel=(Y<y)&(Y>=y-win); o=np.argpartition(-score(Aall,Ball,Nall,sel),1000)[:1000]
            for jj in j:
                v=R["old" if era[jj]==0 else "new"]; mk=(v["idx"].year==y)&(np.arange(len(v["idx"]))>=i0); P.append(avg(o,I,F,v["E"],i0)[mk]); Q.append(v["base"][mk]); C.append(v["cash"][mk]); H.append(v["hold"][mk])
        P,Q,C,H=map(np.concatenate,(P,Q,C,H)); print(f"C. re-picked every January from {lab}, 1996-2026")
        if win==99: rep("holding gold",H,C,H,None); rep("current rule",Q,C,H,None); np.save("/tmp/wf.npy",np.c_[P,Q,C,H])
        rep("best 1,000 re-picked yearly",P,C,H,None)
    # what do the versions that are good in both eras share?
    z=np.minimum(sc["old"]-np.median(sc["old"]),sc["new"]-np.median(sc["new"])); names=["target","size power","cap","band","short","floor","share power","drop brake","yield brake"]; print("Effect of each knob (average per-risk, old / new):")
    for i,nmk in enumerate(names):
        if nmk in("target","cap"): continue
        print("  ",nmk,{float(u):f"{sc['old'][F[:,i]==u].mean():+.2f}/{sc['new'][F[:,i]==u].mean():+.2f}" for u in np.unique(F[:,i])})
    pure=(I[:,6:11]==I[:,6:7]).all(1); print("   trend type",{n_:f"{sc['old'][pure&(I[:,6]==k)].mean():+.2f}/{sc['new'][pure&(I[:,6]==k)].mean():+.2f}" for k,n_ in enumerate(("vs past","vs average","breakout","strength"))}); print("   number of trend lengths",{k:f"{sc['old'][I[:,0]==k].mean():+.2f}/{sc['new'][I[:,0]==k].mean():+.2f}" for k in range(1,6)}); print("   single length",{int(LB[k]):f"{sc['old'][(I[:,0]==1)&(I[:,1]==k)].mean():+.2f}/{sc['new'][(I[:,0]==1)&(I[:,1]==k)].mean():+.2f}" for k in range(0,len(LB),4)})
    np.savez_compressed("/tmp/million.npz",old=sc["old"],new=sc["new"])
    print("Luck check, scrambled gold, 100k versions each:"); rg=np.random.default_rng(3); sub=slice(0,100000)
    print("  real gold best: old %+.2f new %+.2f"%(sc["old"][sub].max(),sc["new"][sub].max()))
    for nm,c in (("old",p),("new",g)):
        mx=[]
        for _ in range(6):
            x=np.log(c).diff().fillna(0).values; k=len(x)//20; b=np.concatenate([x[j*20:j*20+20] for j in rg.permutation(k)]+[x[k*20:]]); d=pd.Series(np.exp(np.cumsum(b))*c.iloc[0],index=c.index); E=prep(d,dff,y10); v=R[nm]; yy=np.searchsorted(v["ys"],c.index.year.values).astype(np.int64); a_,b_=grid(I[sub],F[sub],*E,i0,cost,yy,len(v["ys"])); mx.append(score(a_,b_,v["N"],np.ones(len(v["ys"]),bool)).max())
        print("  scrambled best,",nm,np.round(mx,2))
    print("total",round(time.time()-t0),"s")
