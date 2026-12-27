"""Same signals and sizes as Two Shifts; at 16:00 only the difference between the day's closing position and the night position is traded."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from two_shifts import *
@njit
def endpos(op,F,vw,sig,pc,lev):
    n=len(op); o=np.zeros(n)
    for i in range(n):
        if not (sig[i,30]==sig[i,30] and lev[i]==lev[i] and pc[i]==pc[i]): continue
        c=F[i,359]; u=max(op[i],pc[i])*(1+sig[i,359]); l=min(op[i],pc[i])*(1-sig[i,359]); o[i]=lev[i] if c>max(u,vw[i,359]) else -lev[i] if c<min(l,vw[i,359]) else 0.
    return o
def saved(G,cost,dc=2.,nc=1.,tv=.02):
    d,op,F,NX,vw=G; n=len(d); mv=np.abs(F/op[:,None]-1); cs=np.cumsum(np.vstack([np.zeros((1,390)),mv]),0); sg=np.full_like(mv,np.nan); sg[14:]=(cs[14:n]-cs[:n-14])/14; cl=F[:,-1]; pc=np.r_[np.nan,cl[:-1]]; l1=lev(cl,99)*tv/.02; e=endpos(op,F,vw,sg,pc,np.minimum(dc,l1)); gap=np.r_[(d[1:]-d[:-1]).days,99]; nx=np.where(gap<=5,np.r_[np.minimum(nc,l1)[1:],0],0); nx=np.nan_to_num(nx)
    was=np.abs(e)+nx; now=np.abs(nx-e); return pd.Series((was-now)*cost,index=d),(e>0).mean()
if __name__=="__main__":
    G=grid("qqqususd")
    for lab,c,sf,a in (("original",.5e-4,0,(2.,1.,.02)),("original, bad fills",1e-4,1,(2.,1.,.02))):
        P=parts("qqqususd",c,sf); T=(1+P.day)*(1+P.night)-1; s,k=saved(G,c,*a); money(lab,T["2017-03":]); money(lab+" + netting",(T+s.reindex(T.index).fillna(0))["2017-03":]); print(f"   days ending long {k*100:.0f}%, saved {s.mean()*252*100:.2f}% a year")
