import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from gold_roi import *
def sell(H=21,k0=0.,wid=1.,look=60,sv=.015,bv=.005,fee=.10,mode="trend",v0=None):
    tr=np.sign(g-g.shift(look)).values; C=np.zeros(n); P=np.zeros(n); log=[]
    for i in range(max(look,60),n-1):
        S,v=G[i],V0[i]
        if v!=v or tr[i]!=tr[i] or tr[i]==0: continue
        put={"trend":tr[i]>0,"put":True,"call":False,"flip":tr[i]<0}[mode]; sg=-1 if put else 1; up=not put
        w=v*sqrt(H/252)*S; k1=S+sg*k0*w; k2=k1+sg*wid*w; W=abs(k2-k1)
        def val(j):
            tau=(H-(j-i))/252
            if tau<=0: return min(W,max(0,sg*(G[j]-k1)))
            vv=(V0[j] if V0[j]==V0[j] else v)
            return bs(G[j],k1,tau,vv-(sv+bv)/2,up,F[j])-bs(G[j],k2,tau,vv-(sv+bv)/2,up,F[j])
        cr=bs(S,k1,H/252,v-sv,up,F[i])-bs(S,k2,H/252,v-bv,up,F[i])-fee; risk=W-cr; prev=cr; A=P if put else C
        for j in range(i+1,min(i+H,n-1)+1):
            x=val(j); A[j]+=(prev-x)/risk/H; prev=x
        if i+H<n: log.append((g.index[i],put,(cr-val(i+H))/risk,cr,risk))
    s=lambda a:pd.Series(a,index=g.index)["2008-09":]
    return s(C),s(P),pd.DataFrame(log,columns=["d","put","ret","cr","risk"])
rg=g.pct_change()
def alpha(p):
    x=pd.concat([p,rg.clip(lower=-9),rg*(np.sign(g-g.shift(60)).shift(1))],axis=1).dropna(); x=x.resample("ME").sum(); X=np.c_[np.ones(len(x)),x.iloc[:,1:]]; y=x.iloc[:,0].values
    b,*_=np.linalg.lstsq(X,y,rcond=None); e=y-X@b; se=sqrt(e@e/(len(y)-3)*np.linalg.inv(X.T@X)[0,0]); return b[0]*1200,b[0]/se,b[1],b[2]
if __name__=="__main__":
    c_,p_,L=sell(); t_=c_+p_; line("RULE S (on max loss)",t_,True); line("   puts sold in uptrend",p_); line("   calls sold in downtrend",c_)
    print("   win rate %.0f%%, avg trade %+.1f%% of max loss, puts %+.1f%%, calls %+.1f%%"%((L.ret>0).mean()*100,L.ret.mean()*100,L[L.put].ret.mean()*100,L[~L.put].ret.mean()*100)); print("   beyond gold and gold-trend: %+.1f%%/yr t %.1f (beta gold %.2f, trend %.2f)"%alpha(t_))
    for m in ("put","call","flip"): a,b,_=sell(mode=m); line("   control sell: "+m,a+b)
    print("NUDGES")
    for nm,k in (("trend 20d",dict(look=20)),("trend 40d",dict(look=40)),("trend 90d",dict(look=90)),("trend 120d",dict(look=120)),("trend 200d",dict(look=200)),("strikes 0.5/1.5",dict(k0=.5)),("strikes -0.5/0.5",dict(k0=-.5)),("wide wing 2",dict(wid=2.)),("42 days",dict(H=42)),("63 days",dict(H=63)),("10 days",dict(H=10)),("vol 3 pts lower",dict(sv=.03,bv=.02)),("fees x2",dict(fee=.2))):
        a,b,_=sell(**k); line("  "+nm,a+b); print("       puts Sharpe %.2f calls %.2f"%(b.mean()/b.std()*sqrt(252),a.mean()/a.std()*sqrt(252)))
    print("ACCOUNT (share of account at max loss)")
    for f in (.1,.2,.3,.5): print("  ",acct(t_,f))
    # non-overlapping t per start day
    print("t by start day:",[round((lambda z:z.mean()/z.std()*sqrt(len(z)))(L.ret.iloc[o::21]),1) for o in range(0,21,2)])
