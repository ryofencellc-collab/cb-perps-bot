import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from snap_real import *
rd=lambda n:pd.read_csv(f"{R}/data/{n}_1d.csv.gz",parse_dates=["date"]).set_index("date").adj_close
def month_end():
    X=pd.concat([rd("SPY"),rd("IEF")],axis=1).dropna(); X.columns=["s","b"]; r=X.pct_change().fillna(0); ix=X.index; w=.6; o=[]
    for i in range(len(ix)):
        a,c=w*(1+r.s.iloc[i]),(1-w)*(1+r.b.iloc[i]); w=a/(a+c); o.append(w-.6)
        if i+1<len(ix) and ix[i+1].month!=ix[i].month: w=.6
    c=pd.Series(o,index=ix); left=pd.Series(ix,index=ix).groupby([ix.year,ix.month]).cumcount(ascending=False); z=(-c.where((left<=5)&(left>=1),0.)/c.rolling(250).std()).clip(-1,1); p=z.shift(1).fillna(0); f=FF.reindex(ix,method="ffill"); return p*(r.s-r.b)-p.diff().abs().fillna(0)*2e-4-p.abs()*(.015+.01)/252
if __name__=="__main__":
    sh=lambda z:z.mean()/z.std()*np.sqrt(252); T2=pd.read_pickle("/tmp/two.pkl"); M=month_end(); P,q=basket(ALL); ix=T2.index; m=M.reindex(ix).fillna(0); b=q.reindex(ix).fillna(0).where(ix>="2023-01-01",0.); L=pd.DataFrame({t:real(t)[1] for t in ALL}); w=np.minimum(.25,1/L.notna().sum(axis=1).replace(0,np.nan)); lng=(L.clip(lower=0).mul(w,axis=0)).sum(axis=1).shift(1).reindex(ix).fillna(0); fin=lng*(FF.reindex(ix,method="ffill")+.015)/252; s=b-fin.where(ix>="2023-01-01",0)
    print("links since 2023: month-end vs two shifts %.2f, vs snapback %.2f"%(m["2023":].corr(T2["2023":]),m["2023":].corr(s["2023":]))); print("month-end nights in play per year %.0f"%((m!=0).mean()*252))
    A=(1+T2)*(1+.5*s)-1; B=(1+T2)*(1+.5*s+.5*m)-1; o=(1+T2)*(1+.5*m)-1; money("two shifts 2017-22",T2["2017-03":"2022"].rename("x")) if 0 else None
    print("Two Shifts per-risk 17-22: %.2f, with month-end %.2f"%(sh(T2["2017-03":"2022"]),sh(o["2017-03":"2022"])))
    money("two shifts + snap",A["2023":]); money("FULL STACK",B["2023":]); print("  per risk by year without/with:",{y:(round(float(sh(A[str(y)])),2),round(float(sh(B[str(y)])),2)) for y in range(2023,2027)})
    Q=parts("qqqususd"); G=grid("qqqususd"); d,op,F,NX,vw=G; cl=F[:,-1]; pc=np.r_[np.nan,cl[:-1]]; gap=np.r_[99,(d[1:]-d[:-1]).days]; rf=FF.reindex(d,method="ffill").values; dy=run(G,cap=3.,tv=.03)[1][:,0]; lv=np.minimum(1.5,lev(cl,99)*1.5); ng=np.where(gap<=5,lv*(NX[:,1]/pc-1-1e-4)-np.maximum(lv-1,0)*(rf+.015)*gap/365,0.); big=pd.Series((1+dy)*(1+ng)-1,index=d).reindex(ix); money("bigger two shifts + snap x.75",((1+big)*(1+.75*s)-1)["2023":]); money("bigger FULL STACK",((1+big)*(1+.75*s+.75*m)-1)["2023":])
    r=np.random.default_rng(2)
    for nm,x in (("two shifts + snap",A["2023":]),("full stack",B["2023":])):
        for lab,k in (("as tested",1.),("profit cut in half",.5)): y=x-x.mean()*(1-k); v=y.values; e=np.array([np.prod(1+np.concatenate([v[a:a+10] for a in r.integers(0,len(v)-10,26)])[:252]) for _ in range(6000)]); print(f"  {nm}, {lab}: one year on $10k middle ${1e4*np.median(e):,.0f}, 1-in-20 bad ${1e4*np.quantile(e,.05):,.0f}, lose {np.mean(e<1)*100:.0f}%, average week ${v.mean()*5e4:.0f}")
