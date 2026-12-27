"""K7 fund decay pairs and K8 VIX roll, on data already here"""
import os, sys, numpy as np, pandas as pd
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); L=pd.read_csv(f"{R}/wd/lev.csv.gz",index_col=0,parse_dates=True); W=pd.read_csv(f"{R}/wd/wide.csv.gz",index_col=0,parse_dates=True)
def rep(n,x,ref=None):
    x=x.dropna(); x=x[x.ne(0).idxmax():] if x.ne(0).any() else x; k=len(x)//3; sh=lambda z:z.mean()/z.std()*252**.5; e=(1+x).cumprod()
    print(f"{n:34s} from {x.index[0].date()} ROI {(e.iloc[-1]**(252/len(x))-1)*100:6.1f}% drop {(e/e.cummax()-1).min()*100:5.0f}% t {x.mean()/x.std()*len(x)**.5:5.2f} eras "+" ".join(f"{sh(x.iloc[i*k:(i+1)*k]):+.2f}" for i in range(3))+f" 2026 {((1+x['2026':]).prod()-1)*100:+.1f}%"+(f" link {x.corr(ref):+.2f}" if ref is not None else ""))
if __name__=="__main__":
    two=pd.read_pickle("/tmp/two.pkl") if os.path.exists("/tmp/two.pkl") else None; two=two if isinstance(two,pd.Series) or two is None else (two.iloc[:,0] if hasattr(two,"iloc") else None)
    PR=[("TQQQ","SQQQ"),("UPRO","SPXU"),("TNA","TZA"),("SOXL","SOXS"),("FAS","FAZ"),("LABU","LABD"),("NUGT","DUST"),("UCO","SCO"),("BOIL","KOLD"),("AGQ","ZSL"),("YINN","YANG"),("ERX","ERY"),("TMF","TMV"),("TECL","TECS")]
    r=L.pct_change(fill_method=None)
    for bor in (.06,.12):
        S={}
        for a,b in PR:
            x=r[[a,b]].dropna().values; ix=r[[a,b]].dropna().index; wa=wb=.5; o=[]
            for i in range(len(x)):
                g=-(wa*x[i,0]+wb*x[i,1])-bor/252; e=1+g; wa*=(1+x[i,0])/e; wb*=(1+x[i,1])/e
                if i%5==4: g-=5e-4*(abs(wa-.5)+abs(wb-.5)); wa=wb=.5
                o.append(g)
            S[a]=pd.Series(o,index=ix)
        S=pd.DataFrame(S); rep(f"K7 decay, borrow {bor:.0%}",S.mean(axis=1),two)
    print("  by pair:",{k:round(float(S[k].mean()*25200),1) for k in S})
    v=lambda n:pd.read_csv(f"{R}/data/{n}_1d.csv.gz",index_col=0,parse_dates=True)
    q=v("VIX"); c=[k for k in q if k.lower().startswith("close")][0]; tz=lambda s:s.set_axis(pd.to_datetime(s.index,utc=True).tz_localize(None).normalize()); V=tz(v("VIX")[c]); V3=tz(v("VIX3M")[c]); ra=(V3/V).reindex(L.index).ffill(limit=2); vy=r.VIXY; sp=W.SPY.pct_change(fill_method=None).reindex(L.index); beta=(vy.rolling(120).cov(sp)/sp.rolling(120).var()); s=(ra<.95).astype(float)-(ra>1.05).astype(float)
    for m in (1,2):
        hedge=vy-beta.shift(1)*sp; w=(s*(.20/(hedge.rolling(60).std()*252**.5)).clip(upper=1)).shift(1); wl=w.shift(1); rep(f"K8 VIX roll hedged, cost x{m}",wl*hedge-(wl.diff().abs()*(1+beta.shift(2).abs()))*5e-4*m-wl.clip(upper=0).abs()*.06/252,two); 
    print("days",s.value_counts().to_dict())
