import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from payout_math import *
N=40000; R1=draws(X["2023":],N,201); R2=draws(X["2023":],N,202); MS=(1.5,.75,1.); BS=(1.,1.,.5)
def best(R,q,mode,lo,hi):
    for _ in range(22):
        w=(lo+hi)/2; o=sim(R,*q,1.,mode,w,FEE)
        if (o[:,2]>=9000).mean()>=.90: lo=w
        else: hi=w
    return lo
print("B PAYDAY (sizes from draw set 1, scored on set 2)"); keep={}
for nm,q in (("old sizes",BS),("math sizes",MS)):
    o=sim(R2,*q,1.,0,0.,FEE); print(nm,"| nothing taken: odds of $9,000+ %.1f%%"%((o[:,2]>=9000).mean()*100))
    for lab,mode,hi in (("fixed dollars",1,600.),("share of account",2,.05),("share of new profit",3,1.)):
        w=best(R1,q,mode,0.,hi); o=sim(R2,*q,1.,mode,w,FEE); keep[nm,mode]=w
        print(f"   {lab}: {w:.4f} -> avg ${o[:,3].mean():.0f} a week, middle ${np.median(o[:,3]):.0f}, 1-in-10 low ${np.quantile(o[:,3],.1):.0f}, paid in {o[:,4].mean():.0%} of weeks | account end mid ${np.median(o[:,2]):,.0f}, odds $9,000+ {(o[:,2]>=9000).mean():.1%}, $10,000+ {(o[:,2]>=1e4).mean():.1%}")
    for w in (.25,.5,.75,1.):
        o=sim(R2,*q,1.,3,w,FEE); print(f"   take {w:.0%} of new profit: avg ${o[:,3].mean():.0f}, middle ${np.median(o[:,3]):.0f}, 1-in-10 low ${np.quantile(o[:,3],.1):.0f}, paid {o[:,4].mean():.0%} weeks | end mid ${np.median(o[:,2]):,.0f}, $9,000+ {(o[:,2]>=9000).mean():.1%}, 25% drop {(o[:,1]<=-.25).mean():.1%}")
print("\nC TIME, math sizes, five years, nothing taken out until then")
L=draws(X["2023":],10000,203,1260); a,b,c=MS; x=a*L[:,:,0]+b*L[:,:,1]+c*L[:,:,2]-max(b+.5*c-1,0)*FEE; e=1e4*np.cumprod(1+x,1); base=sim(R2,*MS,1.,3,.75,FEE)[:,3].mean()
for lab,avg in (("three quarters of new profit",base),("all new profit",sim(R2,*MS,1.,3,1.,FEE)[:,3].mean())):
    need=1e4*100/avg; hit=np.where((e>=need).any(1),(e>=need).argmax(1),99999); print(f"  {lab}: ${avg:.0f} a week per $10k, account needed for $100 a week ${need:,.0f}; middle wait {np.median(hit)/21:.0f} months; reached within 1y {(hit<252).mean():.0%}, 2y {(hit<504).mean():.0%}, 3y {(hit<756).mean():.0%}, 5y {(hit<1260).mean():.0%}")
print("  account after 1,2,3 years: middle",[f"${v:,.0f}" for v in np.median(e[:,[251,503,755]],0)],"1-in-20 bad",[f"${v:,.0f}" for v in np.quantile(e[:,[251,503,755]],.05,axis=0)])
print("  25%% drop at some point within 3 years: %.0f%%"%(((e[:,:756]/np.maximum.accumulate(np.c_[np.full(len(e),1e4),e[:,:756]],1)[:,1:]-1).min(1)<=-.25).mean()*100))
print("\nReal order since 2023, as tested (not cut), math sizes, three quarters of new profit:")
z=X["2023":].values; o=None; v=hw=1e4; W=[]
for i,(d,n_,s_) in enumerate(z):
    v*=1+a*d+b*n_+c*s_-max(b+.5*c-1,0)*FEE
    if i%5==4: p=.75*max(v-hw,0); v-=p; hw=max(hw,v); W.append(p)
W=np.array(W); k=np.where(W>0)[0]; print("  avg $%.0f a week, paid %.0f%% of weeks, longest stretch without pay %d weeks, account now $%.0f"%(W.mean(),(W>0).mean()*100,np.diff(np.r_[-1,k,len(W)]).max()-1,v))

gap=[]
for i in range(4000):
    r=R2[i]; v=hw=1e4; last=-1; g=0
    for d in range(252):
        v*=1+a*r[d,0]+b*r[d,1]+c*r[d,2]-max(b+.5*c-1,0)*FEE
        if d%5==4:
            if v>hw: v-=.75*(v-hw); hw=v; g=max(g,d//5-last-1); last=d//5
    gap.append(max(g,50-last-1))
print("  longest wait between paydays in a year: middle %.0f weeks, 1-in-10 bad %.0f weeks"%(np.median(gap),np.quantile(gap,.9)))
print("\nCRASH ARITHMETIC, one night on $10,000: QQQ -10%%, snapback stocks -15%% while we hold them long, night size 0.75, snapback 1.0: $%.0f"%(1e4*(-.075-.15)))
