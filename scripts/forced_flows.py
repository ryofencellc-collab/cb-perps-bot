import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from two_shifts import *
rd=lambda n:(lambda d:d.adj_close)(pd.read_csv(f"{R}/data/{n}_1d.csv.gz",parse_dates=["date"]).set_index("date"))
s,b=rd("SPY"),rd("IEF"); X=pd.concat([s,b],axis=1).dropna(); X.columns=["s","b"]; r=X.pct_change().fillna(0); ix=X.index
def drift(th=None):
    w=.6; o=[]
    for i in range(len(ix)):
        a,c=w*(1+r.s.iloc[i]),(1-w)*(1+r.b.iloc[i]); w=a/(a+c); o.append(w-.6)
        if (th is None and i+1<len(ix) and ix[i+1].month!=ix[i].month) or (th is not None and abs(w-.6)>=th): w=.6
    return pd.Series(o,index=ix)
cal=drift(); left=pd.Series(ix,index=ix).groupby([ix.year,ix.month]).cumcount(ascending=False); cal5=cal.where((left<=5)&(left>=1),0.); thr=sum(drift(t) for t in np.arange(0,.026,.005)[1:])/5
def st(nm,q,ev=False):
    q=q["2003":].dropna(); a=q[q!=0] if ev else q; sh=lambda z:z.mean()/z.std()*np.sqrt(252) if len(z)>20 and z.std()>0 else np.nan; tt=lambda z:z.mean()/z.std()*np.sqrt(len(z)) if len(z)>20 else np.nan; y=((1+q).groupby(q.index.year).prod()-1)*100
    print(f"{nm:34s} per-risk 03-16 {sh(q[:'2016']):+.2f} | 17-22 {sh(q['2017':'2022']):+.2f} | 23-25 {sh(q['2023':'2025']):+.2f} | 26 {sh(q['2026':]):+.2f} || t all {tt(q):+.1f}, since 23 {tt(q['2023':]):+.1f} | ROI since 23 {((1+q['2023':]).prod()**(252/len(q['2023':]))-1)*100:+.1f}%/yr | avg per trade since 23 {a['2023':].mean()*1e4:+.1f}bp n{len(a['2023':])} | 24:{y.get(2024,0):+.0f} 25:{y.get(2025,0):+.0f} 26:{y.get(2026,0):+.0f}")
print("R1 rebalancing")
for nm,sg in (("calendar",cal5),("threshold",thr)):
    z=(-sg/(cal if nm=="calendar" else thr).rolling(250).std()).clip(-1,1); p=z.shift(1).fillna(0); c=p.diff().abs().fillna(0)*1e-4; st(f"R1 {nm} SPY vs IEF",p*(r.s-r.b)-2*c); st(f"R1 {nm} SPY only",p*r.s-c); st(f"R1b {nm} long only",p.clip(lower=0)*r.s-p.clip(lower=0).diff().abs().fillna(0)*1e-4)
print("R2/R3 single-stock funds"); T="tsla nvda amd aapl amzn msft nflx".split(); g={t:grid(t+"ususd") for t in T}
for lab,m0 in (("15:30",359),("15:00",329)):
    for thx in (.02,.03,.05):
        A={};N={}
        for t,G in g.items():
            d,op,F,NX,vw=G; cl=F[:,-1]; pc=np.r_[np.nan,cl[:-1]]; mv=F[:,m0]/pc-1; ok=(np.abs(mv)>=thx)&(np.abs(mv)<.3); leg=np.sign(mv)*(cl/NX[:,m0]-1); A[t]=pd.Series(np.where(ok,leg-4e-4,np.nan),index=d); nx=np.r_[NX[1:,1]/cl[:-1]-1,np.nan]; nx=np.where(np.abs(nx)<.3,nx,np.nan); N[t]=pd.Series(np.where(ok,-np.sign(cl/NX[:,m0]-1)*nx-4e-4,np.nan),index=d)
        for k,D in (("R2 ride",A),("R3 fade next am",N)):
            q=pd.DataFrame(D).mean(axis=1).fillna(0); st(f"{k} {lab} move {thx:.0%}+",q,True)
