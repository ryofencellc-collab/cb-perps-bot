import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from noise_area import *
from bot.gold_sized import *
D=pd.read_csv(f"{R}/data/QQQ_1d.csv.gz",parse_dates=["date"]).set_index("date"); f=pd.read_csv(f"{R}/data/macro/fred_DFF.csv").set_axis(["d","r"],axis=1); FF=(pd.to_numeric(f.r,errors="coerce").set_axis(pd.to_datetime(f.d))/100).ffill().shift(2)
def ibs(k=3,cost=2e-4,lo=.13,hi=.5):
    k_=D.adj_close/D.close; o,h,l,c=D.open*k_,D.high*k_,D.low*k_,D.adj_close; b=(c-l)/(h-l).replace(0,np.nan); p=[];x=0
    for v in b: x=1 if (x==0 and v<lo) else 0 if (x==1 and v>hi) else x; p.append(x)
    p=pd.Series(p,index=D.index); new=p.shift(1).fillna(0); old=p.shift(2).fillna(0); rf=FF.reindex(D.index,method="ffill"); return ((1+k*old*(o/c.shift(1)-1))*(1+k*new*(c/o-1))-1-(new-old).abs()*cost*1-new*((k-1)*(rf+.005)+.0095)/252+(1-new)*(rf-.003).clip(lower=0)/252).dropna()
def rep(nm,s,a="2015-02",b=None):
    s=s[a:b]; rf=FF.reindex(s.index,method="ffill")/252; sh=lambda z:z.mean()/z.std()*np.sqrt(252); e=(1+s).cumprod(); y=((1+s).groupby(s.index.year).prod()-1)*100; print(f"{nm:34s} ROI {(e.iloc[-1]**(252/len(s))-1)*100:5.1f}% drop {(e/e.cummax()-1).min()*100:.0f}% per-risk {sh(s-rf):.2f} after May24 {sh((s-rf)['2024-05-10':]):.2f} | "+" ".join(f"{k%100}:{v:+.0f}" for k,v in y.items()))
if __name__=="__main__":
    N=grid("usatechidxusd"); d,o=run(N); n4=pd.Series(o[:,0],index=d); n2=pd.Series(run(N,cap=2.)[1][:,0],index=d); q=D.adj_close.pct_change()
    print("G2"); I=ibs(); rep("IBS dip, 3x Nasdaq 1999-2014",I,"1999-04","2014"); rep("IBS dip, 3x Nasdaq",I); rep("QQQ hold",q)
    try:
        Q=grid("qqqususd"); print("real QQQ",Q[0][0].date(),Q[0][-1].date(),len(Q[0]))
        for c in (.5,1.): dd,oo=run(Q,cost=c*1e-4); s=pd.Series(oo[:,0],index=dd).dropna(); rep(f"noise on real QQQ, {c}bp",s,"2017"); rep("  index version, same dates",n4.reindex(s.index).dropna(),"2017") if c==.5 else None
        dd,oo=run(Q); s=pd.Series(oo[:,0],index=dd).dropna(); j=pd.concat([s,n4],axis=1).dropna(); print("day link %.3f; same after May 2024 %.3f"%(j.corr().iloc[0,1],j["2024-05-10":].corr().iloc[0,1]))
    except Exception as e: print("QQQ minutes not ready",e)
    for nm,x in (("since 2015",n4.dropna()),("after publication",n4["2024-05-10":].dropna())):
        z=pd.concat([x,q,q.abs()],axis=1).dropna().iloc[:,:2]; z.columns=["a","m"]; b=z.a.cov(z.m)/z.m.var(); a=z.a-b*z.m; print(f"K2 {nm}: market link {b:+.2f}, extra {a.mean()*25200:.1f}%/yr t {a.mean()/a.std()*np.sqrt(len(a)):.2f}")
    g=pd.read_csv(f"{R}/data/GLD_1d.csv.gz",parse_dates=["date"]).set_index("date").close; rf=lambda i:FF.reindex(i,method="ffill"); G=fast(g,rf(g.index),target(g,cap=1.),cost=2e-4); t=pd.read_csv(f"{R}/wd/lev.csv.gz",index_col=0,parse_dates=True).TQQQ.dropna(); T=fast(t,rf(t.index),target(t,cap=1.,tv=.40),cost=1e-3/2)
    A=pd.concat([n2.rename("n"),G.rename("g"),T.rename("t")],axis=1).dropna(subset=["g","t"]).fillna(0); C=A.n+.5*A.g+.5*A.t; print("\nlinks",A["2015-02":].corr().round(2).values.tolist()); rep("noise max 2x",A.n); rep("gold rule 1x",A.g); rep("TQQQ rule",A.t); rep("COMBO",C); rep("SPY",pd.read_csv(f"{R}/data/SPY_1d.csv.gz",parse_dates=["date"]).set_index("date").adj_close.pct_change()); C.to_pickle("/tmp/combo.pkl"); A.to_pickle("/tmp/parts.pkl")
