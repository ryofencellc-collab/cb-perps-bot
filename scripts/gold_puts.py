import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from gold_structural import *
ff=pd.read_csv(f"{R}/data/macro/fred_DFF.csv"); ff.columns=["d","r"]; ff=(pd.to_numeric(ff.r,errors="coerce").set_axis(pd.to_datetime(ff.d))/100).reindex(g.index).ffill().fillna(0)
def daily_mtm(hair=.01,fee=.06,s1=1.,s2=2.,skew=0.,H=21):
    """Marked to market every day: each day opens 1/21 of a put spread; P&L as % of max risk of the full book."""
    G=g.values; V=(gv-hair).values; F=ff.values; n=len(G); pnl=np.zeros(n)
    for i in range(60,n-1):
        S,v=G[i],V[i]
        if v!=v: continue
        w=v*sqrt(H/252)*S; k1,k2=S-s1*w,S-s2*w
        val=lambda j:(bs(G[j],k1,(H-(j-i))/252,(V[j] if V[j]==V[j] else v),False,F[i])-bs(G[j],k2,(H-(j-i))/252,(V[j] if V[j]==V[j] else v)*(1+skew),False,F[i])) if j<i+H else min(w*(s2-s1),max(0,k1-G[j]))
        c0=val(i); risk=w*(s2-s1)-c0+fee; prev=c0; pnl[i]-=fee/risk/H
        for j in range(i+1,min(i+H,n-1)+1):
            x=val(j); pnl[j]+=(prev-x)/risk/H; prev=x
    return pd.Series(pnl,index=g.index)["2008-09":]
def show(nm,p):
    y=p.groupby(p.index.year).sum(); e=p.cumsum(); sh=lambda z:z.mean()/z.std()*sqrt(252); m=p.resample("ME").sum(); r=g.pct_change().reindex(p.index); rm=r.resample("ME").sum(); b=m.cov(rm)/rm.var(); a=m-b*rm
    print(f"{nm:30s} {p.mean()*25200:+.1f}% of risk/yr, Sharpe {sh(p):.2f} [08-14 {sh(p[:'2014']):.2f} | 15-22 {sh(p['2015':'2022']):.2f} | 23-26 {sh(p['2023':]):.2f}] worst drop {(e-e.cummax()).min()*100:.0f}% | beta {b:.2f}, beyond gold {a.mean()*1200:+.1f}%/yr (t {a.mean()/a.std()*sqrt(len(a)):.1f}) | up yrs {(y>0).sum()}/{len(y)} 2026 {y[2026]*100:+.0f}%"); return y
if __name__=="__main__":
    y=show("put spread 1sd/2sd",daily_mtm()); print("  by year % of risk",(y*100).round(0).astype(int).to_dict())
    show(" vol 2 points lower",daily_mtm(hair=.03)); show(" double fees",daily_mtm(fee=.12)); show(" lower wing 10% dearer",daily_mtm(skew=.1)); show(" 0.5/1.5sd",daily_mtm(s1=.5,s2=1.5)); show(" 1.5/2.5sd",daily_mtm(s1=1.5,s2=2.5)); 
    show("(hold gold, same table)",g.pct_change()["2008-09":])
