import sys, os
sys.path.insert(0,os.path.dirname(__file__))
from causes import *
import numba as nb
CT=rd("cd/cty_adj.csv.gz"); HD=CT[["SPY","IEF","HYG"]].dropna(); A0=rd("cd/cef_adj.csv.gz").reindex(HD.index); U=rd("cd/cef_usd.csv.gz").reindex(HD.index); r0=A0.pct_change(fill_method=None); rb=r0.where(~(r0.abs()>.25),0.); A=(1+rb.fillna(0)).cumprod().where(A0.notna()); ix=A.index
sp=HD.pct_change(fill_method=None).fillna(0); liqd=(U.rolling(60).median()>.3); av=rb.where(liqd).mean(axis=1).fillna(0); Rn=rb.values; F4=np.c_[sp.values,av.values]; LQ=(liqd&(rb.notna().rolling(250).mean()>.97)).values; Y0=np.nan_to_num(Rn); N,K=A.shape
sh=lambda z:z.mean()/z.std()*252**.5
def yr(T,c="hedged"): x=T[c]; q=x[x.index>=2016]; w=x[x.index>=2017]; return f"{c} {x.mean()*100:+.2f}% up {(x>0).mean():.0%} t {tt(x):.1f} worst {x.min()*100:+.1f}% | 2016+ {q.mean()*100:+.2f}% up {(q>0).mean():.0%} t {tt(q):.1f}"
if __name__=="__main__":
    base=events(A,U,HD,0,20,.0015); print("K1 base",yr(base)); print("       ",yr(base,"raw")); print("        by year raw"," ".join(f"{y%100:02d}:{v*100:+.1f}" for y,v in base.raw.items())); 
    A1=A.copy(); 
    # rank on prior close: shift ranking only
    def prior(n=20,off=4,hold=15,cost=.0015):
        o={}
        for y in range(2008,2026):
            me=ix[(ix.year==y)&(ix.month==12)]; e=ix.get_loc(me[-off]); x=ix.get_loc(me[-1])+hold; s=max(ix.get_loc(ix[ix.year==y][0])-1,0); d=e-1; ok=LQ[d]&A.iloc[s].notna().values; p=(A.iloc[d]/A.iloc[s]-1)[ok].dropna().nsmallest(n).index; g=(A[p].iloc[x]/A[p].iloc[e]-1); X=np.c_[np.ones(250),sp.values[e-250:e]]; b=np.linalg.lstsq(X,rb[p].iloc[e-250:e].mean(axis=1).fillna(0).values,rcond=None)[0][1:]; m=(HD.iloc[x]/HD.iloc[e]-1).values; path=(A[p].iloc[e:x+1]/A[p].iloc[e]).mean(axis=1); o[y]=dict(raw=g.mean()-2*cost,hedged=g.mean()-(b*m).sum()-2*cost-abs(b).sum()*2e-4,b0=b[0],b1=b[1],b2=b[2],dip=(path/path.cummax()-1).min(),spy=m[0],upf=(g>0).mean())
        return pd.DataFrame(o).T
    P=prior(); print("K1 ranked a day before",yr(P)); print("       ",yr(P,"raw")," worst dip inside",f"{P.dip.min()*100:.1f}% typical {P.dip.median()*100:.1f}%"," SPY same days %+.2f%%"%(P.spy.mean()*100)); print("hedge sizes avg",P[["b0","b1","b2"]].mean().round(2).to_dict()); G=[(o_,h,n,q.mean(),q[q.index>=2017].mean()) for o_ in (2,4,6,8,10,12) for h in (5,10,15,20,25) for n in (10,20,40) for q in [events(A,U,HD,0,n,.0015,off=o_,hold=h).hedged]]; G=pd.DataFrame(G); print("nudges since 2017 positive: %.0f%%, average %+.2f%%"%((G[4]>0).mean()*100,G[4].mean()*100))
    # residuals: rolling betas refreshed every 5 days
    B=np.zeros((N,4,K)); B3=np.zeros((N,3,K)); Al=np.zeros((N,K)); last=None
    for i in range(251,N):
        if i%5==0 or last is None:
            X=np.c_[np.ones(250),F4[i-250:i]]; Y=Y0[i-250:i]; last=(np.linalg.lstsq(X,Y,rcond=None)[0],np.linalg.lstsq(X[:,:4],Y,rcond=None)[0])
        B[i],B3[i],Al[i]=last[0][1:],last[1][1:],last[0][0]
    res=Y0-np.einsum("ij,ijk->ik",F4,B); cs=np.cumsum(res,0); wk=(ix.to_series().dt.weekday>ix.to_series().shift(-1).dt.weekday).fillna(False).values
    @nb.njit
    def lazy(S,LQ,chk,out,n,lo):
        N,K=S.shape; P=np.zeros((N,K)); h=np.zeros(K,np.bool_)
        for i in range(lo,N-2):
            if chk[i]:
                s=np.where(LQ[i],S[i],np.inf); rk=np.argsort(np.argsort(s))
                for k in range(K):
                    if h[k] and (rk[k]>=out or not LQ[i,k]): h[k]=False
                o=np.argsort(s)
                for j in range(n):
                    if h.sum()>=n: break
                    if not h[o[j]] and LQ[i,o[j]]: h[o[j]]=True
            P[i+2]=h/n
        return P
    def book(L,ex,daily,c,n=20):
        S=cs.copy(); S[L:]=cs[L:]-cs[:-L]; P_=lazy(S,LQ,np.ones(N,bool) if daily else wk,ex,n,260); H=np.einsum("ik,ijk->ij",P_,np.roll(B3,2,0)); tn=np.abs(np.diff(P_,axis=0,prepend=0)).sum(1); x=(P_*Y0).sum(1)-(H*sp.values).sum(1)-tn*c-np.abs(np.diff(H,axis=0,prepend=0)).sum(1)*2e-4; return pd.Series(x,index=ix)["2008-07":],tn[260:].mean()*5,P_
    out=[]
    for L in (3,5,10,20):
        for ex in (20,60,120):
            for dl in (True,False): x,t,_=book(L,ex,dl,.001); out.append((L,ex,dl,sh(x[:"2016"]),t))
    O=pd.DataFrame(out,columns="days sellrank daily s0816 turn".split()).sort_values("s0816",ascending=False); print("\nK9b picked on 2008-16 only:\n",O.round(2).to_string(index=False)); z=O.iloc[0]; two=pd.read_pickle("/tmp/two.pkl"); two=two if isinstance(two,pd.Series) else two.iloc[:,0]
    for c in (0,.0005,.001,.0015,.0025):
        x,t,P_=book(int(z.days),int(z.sellrank),bool(z.daily),c); y=x["2017":]; e=(1+y).cumprod(); print(f"  cost {c*1e4:3.0f}bp: 17-19 {sh(x['2017':'2019']):+.2f} 20-22 {sh(x['2020':'2022']):+.2f} 23-26 {sh(x['2023':]):+.2f} | 2017+ ROI {(e.iloc[-1]**(252/len(y))-1)*100:.1f}% t {tt(y):.1f} per-risk {sh(y):.2f} drop {(e/e.cummax()-1).min()*100:.0f}% | 2026 {((1+x['2026':]).prod()-1)*100:+.1f}% link {y.corr(two):+.2f}")
    x,_,_=book(int(z.days),int(z.sellrank),bool(z.daily),.001); print("  years 10bp:",{int(k):round(v*100,1) for k,v in (1+x).groupby(x.index.year).prod().sub(1).items()})
    pd.to_pickle(dict(x=x,z=z,P=P),"/tmp/cef.pkl")
