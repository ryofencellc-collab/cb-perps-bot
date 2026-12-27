"""Run the thesis exam. `python gold_thesis.py old` runs inside GitHub Actions: LBMA daily prices are read in memory, never saved."""
import os, sys, json, urllib.request
import numpy as np, pandas as pd
ROOT=os.path.join(os.path.dirname(__file__),".."); sys.path.insert(0,ROOT)
from bot.gold_sized import *
rng=np.random.default_rng(11)
f=pd.read_csv(f"{ROOT}/data/macro/fred_DFF.csv"); f.columns=["d","r"]; DFF=(pd.to_numeric(f.r,errors="coerce").set_axis(pd.to_datetime(f.d))/100).ffill().shift(2)
def ex(q,rate): z=(q-rate/252).dropna(); return z
sharpe=lambda z: z.mean()/z.std()*np.sqrt(252)
roi=lambda q:((1+q).prod()**(252/len(q))-1)*100
dd=lambda q:(lambda e:(e/e.cummax()-1).min()*100)((1+q).cumprod())
def shift_test(c,rate,w,n=5000):
    w=w.dropna(); r=c.pct_change().shift(-1).reindex(w.index).fillna(0).values; cs=rate.reindex(w.index).ffill().values/252; W=w.values; x=r-cs
    s=lambda v:(v*x).mean()/(v*x).std(); real=s(W); N=len(W)
    z=np.array([s(np.roll(W,k)) for k in rng.integers(250,N-250,n)]); return (real>z).mean()*100, real*np.sqrt(252), np.median(z)*np.sqrt(252)
def era(nm,c,keep=False):
    rate=DFF.reindex(c.index,method="ffill"); out=[]
    P=lambda *a: (print(*a),out.append(" ".join(map(str,a))))
    H=fast(c,rate,pd.Series(1.,index=c.index)); D={}
    books={"hold gold":pd.Series(1.,index=c.index),"rule 2x":target(c),"rule 1x":target(c,cap=1.),"long/short":target(c,LS_LOOKS,2.,True),
           "trend only (1x or cash)":sum((c>c.shift(k)).astype(float) for k in LOOKS)/4,
           "sizing only":(TARGET/(c.pct_change().ewm(span=30,min_periods=30).std()*np.sqrt(252))).clip(upper=2)}
    st=c.index[251]; P(f"== {nm}: {st.date()} to {c.index[-1].date()} ({len(c)-251} days)")
    for k,w in books.items():
        q=fast(c,rate,w)[st:]; D[k]=q; P(f"  {k:24s} ROI {roi(q):5.1f}%  per-risk {sharpe(ex(q,rate)):+.2f}  worst drop {dd(q):.0f}%")
    P(f"  cash                     ROI {(np.exp((np.log1p(rate[st:]/252)).mean()*252)-1)*100:5.1f}%")
    for k in ("rule 2x","rule 1x","long/short"):
        a,b,m=shift_test(c,rate,books[k][st:]); P(f"  timing test {k}: beats {a:.1f}% of random dates (real {b:+.2f}, random {m:+.2f})")
    hs=sharpe(ex(D["hold gold"],rate)); win=0; T=1000; ss=[]
    for _ in range(T):
        ks=tuple(rng.integers(10,301,rng.integers(2,6))); q=fast(c,rate,target(c,ks,2.,span=int(rng.integers(10,91))))[c.index[320]:]; s=sharpe(ex(q,rate)); ss.append(s); win+=s>hs
    P(f"  random settings beating hold per unit of risk: {win/T*100:.0f}% (middle {np.median(ss):+.2f}, hold {hs:+.2f})")
    return D,rate,out
def alpha(q,h,rate):
    y=ex(q,rate); x=ex(h,rate).reindex(y.index); X=np.c_[np.ones(len(x)),x]; b=np.linalg.lstsq(X,y,rcond=None)[0]; e=y.values-X@b
    L=20; u=X*e[:,None]; S=u.T@u                       # Newey-West
    for k in range(1,L+1): G=u[k:].T@u[:-k]; S+=(1-k/(L+1))*(G+G.T)
    I=np.linalg.inv(X.T@X); return b[0]*25200,b[0]/np.sqrt((I@S@I)[0,0]),b[1]
if __name__=="__main__":
    mode=sys.argv[1] if len(sys.argv)>1 else "new"; g=pd.read_csv(f"{ROOT}/data/GLD_1d.csv.gz",parse_dates=["date"]).set_index("date")
    D,rate,o1=era("GLD",g.close); lines=o1; dump={}
    for k in ("rule 2x","rule 1x","long/short"): lines.append("  extra beyond holding, %s: %+.1f%%/yr, t %.2f, gold share %.2f"%((k,)+alpha(D[k],D["hold gold"],rate)))
    if mode=="old":
        raw=json.load(urllib.request.urlopen(urllib.request.Request("https://prices.lbma.org.uk/json/gold_pm.json",headers={"User-Agent":"Mozilla/5.0"}),timeout=120))
        p=pd.Series({pd.Timestamp(x["d"]):x["v"][0] for x in raw}).astype(float).sort_index(); p=p[p>0]["1970":"2004-11-17"]; p=p[(p.pct_change().abs()<.25)|p.pct_change().isna()]
        D2,r2,o2=era("London daily, untouched",p); lines+=o2
        for a,b in (("1971","1980"),("1981","2000"),("2001","2004")): lines.append(f"  {a}-{b}: "+", ".join(f"{k} {roi(D2[k][a:b]):.1f}%" for k in ("hold gold","rule 2x","rule 1x","long/short"))+f", cash {(r2[a:b].mean())*100:.1f}%")
        for k in ("rule 2x","rule 1x","long/short"):
            lines.append("  extra beyond holding, %s: %+.1f%%/yr, t %.2f, gold share %.2f"%((k,)+alpha(D2[k],D2["hold gold"],r2)))
            q=pd.concat([D2[k],D[k]]); h=pd.concat([D2["hold gold"],D["hold gold"]]); R=pd.concat([r2[D2[k].index[0]:],rate[D[k].index[0]:]]); lines.append("  JOINED 1971-2026, %s: extra %+.1f%%/yr, t %.2f; ROI %.1f%% vs hold %.1f%%"%((k,)+alpha(q,h,R)[:2]+(roi(q),roi(h))))
    st="2005-11-18"; lines.append("== $10,000 account, whole shares, next-open fills")
    for nm,w in (("hold gold",pd.Series(1.,index=g.index)),("rule 2x",target(g.close)),("rule 1x",target(g.close,cap=1.)),("long/short",target(g.close,LS_LOOKS,2.,True))):
        e,fl=replay(g,rate,w if nm!="hold gold" else w,st); q=e.equity.pct_change().dropna(); y=e.equity.groupby(e.index.year).last().pct_change()*100
        lines.append(f"  {nm:12s} $10,000 -> ${e.equity.iloc[-1]:,.0f}  ROI {roi(q):.1f}%  worst drop {dd(q):.0f}%  2025 {y[2025]:+.0f}% 2026 {y[2026]:+.0f}%  fills {len(fl)/21.1:.0f} a year")
    open(f"{ROOT}/reports/gold_thesis_results.txt","w").write("\n".join(lines)+"\n"); print("\n".join(lines[len(o1):]))
