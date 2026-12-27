import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from sizing_math import *
import numba as nb
P=parts("qqqususd")["2017-03":]; X=pd.DataFrame(dict(D=P.day,N=P.night,S=basket(ALL)[1].reindex(P.index).fillna(0)))
m=np.array([4.04,3.93,6.73])*1e-4; se=np.array([1.32,1.37,4.72])*1e-4; FEE=.0564/252
def draws(src,n,seed,days=252):
    r=np.random.default_rng(seed); Z=(src-src.mean()).values; k=days//10+1
    I=(r.integers(0,len(Z)-10,(n,k))[:,:,None]+np.arange(10)).reshape(n,-1)[:,:days]; return Z[I]+(m+se*r.standard_normal((n,3)))[:,None,:]
@nb.njit(parallel=True)
def sim(R,a,b,c,h,mode,w,fee,F=.25):
    """h: loss from peak where the brake starts (>=F means no brake). mode 0 none 1 fixed $ 2 share of account 3 share of new profit"""
    n,T,_=R.shape; o=np.empty((n,5))
    for i in nb.prange(n):
        e=1.;pk=1.;dd=0.;v=1e4;hw=1e4;paid=0.;wk=0;tot=0.
        for d in range(T):
            g=1. if h>=F else min(1.,max(0.,(e/pk-(1-F))/(F-h)))
            x=g*(a*R[i,d,0]+b*R[i,d,1]+c*R[i,d,2])-max(g*(b+.5*c)-1,0.)*fee
            e*=1+x; pk=max(pk,e); dd=min(dd,e/pk-1); v*=1+x; tot+=x
            if d%5==4 and mode>0:
                p=w if mode==1 else (w*v if mode==2 else w*max(v-hw,0.)); p=min(p,max(v,0.)); v-=p; paid+=p; wk+=p>0
                if mode==3: hw=max(hw,v)
        o[i]=(e,dd,v,paid/(T/5),wk/(T/5)); 
    return o
def stat(o): e=o[:,0]; return dict(mid=np.median(e),bad=np.quantile(e,.05),lose=(e<1).mean(),p25=(o[:,1]<=-.25).mean(),p20=(o[:,1]<=-.20).mean(),avgweek=(e.mean()**(1/50.4)-1)*1e4)
show=lambda s:" ".join(f"{k} {v:.3f}" if k!="avgweek" else f"week ${v:.0f}" for k,v in s.items())
if __name__=="__main__":
    N=40000; calm=draws(X["2023":],N,101); rough=draws(X,N,102); MS=(1.5,.75,1.); BS=(1.,1.,.5)
    print("daily swings % since 2023",(X["2023":].std()*100).round(2).tolist(),"since 2017",(X.std()*100).round(2).tolist())
    print("0 AUDIT"); 
    for nm,q in (("old sizes",BS),("math sizes",MS)):
        for l,R in (("2023+",calm),("2017+",rough)): print("  ",nm,l,show(stat(sim(R,*q,1.,0,0.,FEE))))
    pick=[draws(X["2023":],8000,1),draws(X,8000,2)]; out=[]
    for q in A:
        for h in (1.,0.,.05,.10,.15):
            s=[stat(sim(R,*q,h,0,0.,FEE)) for R in pick]; out.append((*q,h,max(z["p25"] for z in s),np.mean([z["avgweek"] for z in s]),np.mean([z["mid"] for z in s]),max(z["p20"] for z in s)))
    T=pd.DataFrame(out,columns="day night snap brake p25 week mid p20".split()); T.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","reports","payout_math_grid.csv"),index=False)
    # snapback capped at 1.0 as in the frozen rule and freely
    print("\nA BRAKE")
    for lab,U in (("any snapback size",T),("snapback at most 1.0",T[T.snap<=1.])):
        print(" ",lab)
        for h in (1.,0.,.05,.10,.15):
            z=U[(U.brake==h)&(U.p25<=.045)].sort_values("week").iloc[-1]; q=(z.day,z.night,z.snap); s1,s2=[stat(sim(R,*q,h,0,0.,FEE)) for R in (calm,rough)]
            x=X["2017":]; f=sim(x.values[None],*q,h,0,0.,FEE)[0]; e=1.;pk=1.;L=[]
            for d,n_,s_ in x.assign(S=x.S.where(x.index>="2023",0)).values:
                g=1. if h>=.25 else min(1.,max(0.,(e/pk-.75)/(.25-h))); r_=g*(q[0]*d+q[1]*n_+q[2]*s_)-max(g*(q[1]+.5*q[2])-1,0)*FEE; e*=1+r_; pk=max(pk,e); L.append(r_)
            L=np.array(L); c_=np.cumprod(1+L); print(f"   brake from {'none' if h==1 else f'-{h:.0%}'}: sizes {tuple(float(v) for v in q)} | fresh calm {show(s1)} | fresh rough {show(s2)} | real order per-risk {L.mean()/L.std()*252**.5:.2f} drop {(c_/np.maximum.accumulate(c_)-1).min():.1%} ROI {c_[-1]**(252/len(L))-1:.1%}")
