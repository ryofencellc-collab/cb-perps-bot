import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from daily_payers import *
from bot.gold_sized import *
def parts(inst,cost=.5e-4,shift=0,dcap=2.,ncap=1.,dirn=None):
    G=grid(inst,dirn); d,op,F,NX,vw=G; cl=F[:,-1]; pc=np.r_[np.nan,cl[:-1]]; gap=np.r_[99,(d[1:]-d[:-1]).days]; day=run(G,cap=dcap,cost=cost,shift=shift)[1][:,0]; lv=lev(cl,ncap); ng=np.where(gap<=5,lv*(NX[:,1]/pc-1-2*cost),0.); return pd.DataFrame(dict(day=day,night=ng),index=d).dropna()
def money(nm,s,a=None):
    s=s[a:]; e=(1+s).cumprod(); n=len(s); wk=(1+s).resample("W-FRI").prod()-1; mo=(1+s).resample("ME").prod()-1; y=((1+s).groupby(s.index.year).prod()-1)*100; hi=e.cummax(); u=(e<hi).astype(int); w=u.groupby((u==0).cumsum()).sum().max(); sh=lambda z:z.mean()/z.std()*np.sqrt(252); q=lambda z:((1+z).prod()**(252/len(z))-1)*100
    print(f"{nm:34s} ROI {q(s):5.1f}% drop {(e/hi-1).min()*100:.0f}% per-risk {sh(s):.2f} [23-25 {sh(s['2023':'2025']):.2f}, 26 {sh(s['2026':]):.2f}, after May24 {q(s['2024-05-10':]):.0f}%/yr] | weeks up {(wk>0).mean()*100:.0f}% months up {(mo>0).mean()*100:.0f}% | $10k: avg week ${wk.mean()*1e4:.0f} (2026 ${wk['2026'].mean()*1e4:.0f}) worst week ${wk.min()*1e4:.0f} worst month ${mo.min()*1e4:.0f} wait {w}d | "+" ".join(f"{k%100}:{v:+.0f}" for k,v in y.items()))
if __name__=="__main__":
    for inst,nm in (("usatechidxusd","Nasdaq index"),("qqqususd","REAL QQQ")):
        for c,sf in ((.5,0),(1.,1)):
            P=parts(inst,c*1e-4,sf); print(f"\n{nm}, {c} bp"+(", 1 min late" if sf else "")+f", link {P.corr().iloc[0,1]:+.2f}"); money("day shift",P.day); money("night shift",P.night); T=(1+P.day)*(1+P.night)-1; money("TWO SHIFTS",T); 
            if nm=="REAL QQQ" and c==.5: Q=T; QP=P
    P=parts("usa500idxusd"); money("S&P index two shifts",(1+P.day)*(1+P.night)-1)
    f=pd.read_csv(f"{R}/data/macro/fred_DFF.csv").set_axis(["d","r"],axis=1); FF=(pd.to_numeric(f.r,errors="coerce").set_axis(pd.to_datetime(f.d))/100).ffill().shift(2); g=pd.read_csv(f"{R}/data/GLD_1d.csv.gz",parse_dates=["date"]).set_index("date").close; Gd=fast(g,FF.reindex(g.index,method="ffill"),target(g,cap=1.),cost=2e-4); print(); money("REAL QQQ two shifts + half gold",Q+.5*Gd.reindex(Q.index).fillna(0))
    D=pd.read_csv(f"{R}/data/QQQ_1d.csv.gz",parse_dates=["date"]).set_index("date"); money("QQQ hold",D.adj_close.pct_change(),"2017-02")
    q=D.adj_close.pct_change(); z=pd.concat([Q,q],axis=1).dropna(); z.columns=["a","m"]; b=z.a.cov(z.m)/z.m.var(); a=z.a-b*z.m; print(f"market link {b:.2f}, extra beyond QQQ {a.mean()*25200:.1f}%/yr t {a.mean()/a.std()*np.sqrt(len(a)):.2f}; after publication t {(lambda k:k.mean()/k.std()*np.sqrt(len(k)))(a['2024-05-10':]):.2f}"); Q.to_pickle("/tmp/two.pkl")
