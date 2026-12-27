"""L7: does the snapback show up on every stock with a 2x fund? 1,500 stocks, Oct-Dec 2026"""
import os, re, numpy as np, pandas as pd
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); OLD="TSLA NVDA AMD AAPL AMZN MSFT NFLX PLTR GOOGL MU AVGO INTC BABA".split(); SEEN=open("/tmp/fresh24.txt").read().upper().split()+"JNJ PG KO PEP MCD UPS".split()
tt=lambda x:x.mean()/x.std()*len(x)**.5 if len(x)>5 else np.nan
def load():
    m=pd.read_parquet(f"{R}/ip/m5.parquet"); m.index.names=["ts","t"]; m=m.reset_index(); ts=pd.to_datetime(m.ts,utc=True).dt.tz_convert("America/New_York"); m["d"]=ts.dt.tz_localize(None).dt.normalize(); m["hm"]=ts.dt.hour*100+ts.dt.minute; P=lambda hm,c:m[m.hm==hm].pivot_table(index="d",columns="t",values=c); D=pd.read_csv(f"{R}/ip/daily.csv.gz"); D.columns=["d","t"]+list(D.columns[2:]); D["d"]=pd.to_datetime(D.d); C=D.pivot(index="d",columns="t",values="Close"); U=(D.assign(u=D.Close*D.Volume/1e6)).pivot(index="d",columns="t",values="u"); return m,P,C,U
def funds(names):
    f=pd.read_csv(f"{R}/fl/funds.csv"); f=f[f.name.str.contains(r"[23](?:\.\d+)?\s?X\b|Ultra",case=False,regex=True)]; S={}; al={"NVIDIA":"NVDA","ALPHABET":"GOOGL","TESLA":"TSLA"}
    for n,u in zip(f.name,f.usd_m):
        w=[al.get(x.upper(),x) for x in re.findall(r"[A-Za-z]+",n)]; w=[x for x in w if x.isupper() and len(x)>=2 and x in names and x not in {"ETF","REX","DAILY","ETN","US","AI","SP","QQQ","TR"}]
        for x in set(w): S[x]=S.get(x,0)+(u if u==u else 0)
    return pd.Series(S)
def trades(P,C,exitc=("O",930),th=.05,cost=5e-4,cut=1555):
    p15=P(1455,"Close"); p55=P(1550,"Close"); cl=P(1555,"Close"); nx=P(exitc[1],"Open" if exitc[0]=="O" else "Close").shift(-1); pc=C.shift(1).reindex(p15.index)[p15.columns]; mv=p15/pc-1; late=p55/p15-1; late,cl,nx=[x.reindex_like(mv) for x in(late,cl,nx)]; g=nx/cl-1; ok=(mv.abs()>=th)&(mv.abs()<.5)&(late!=0)&late.notna()&g.notna(); bad=(ok&(g.abs()>=.5)).sum().sum(); ok&=g.abs()<.5; r=(-np.sign(late)*g-2*cost).where(ok); return r,late,bad
def show(n,r,cols):
    z=r[[c for c in cols if c in r]].stack().dropna(); 
    if len(z)<8: print(f"{n:40s} only {len(z)} trades"); return
    d=z.groupby(level=0).mean(); print(f"{n:40s} names {z.index.get_level_values(1).nunique():4d} trades {len(z):5d} nights {len(d):3d} | per trade {z.mean()*1e4:+6.1f} bp | night avg {d.mean()*1e4:+6.1f} bp t {tt(d):+.1f} up {(d>0).mean():.0%} | middle trade {z.median()*1e4:+.1f}")
if __name__=="__main__":
    m,P,C,U=load(); names=set(C.columns); F=funds(names); print("stocks with a 2x fund in our 1,500:",len(F)); A=[t for t in F.index if t not in OLD+SEEN]; W=[t for t in names if t not in F.index and t not in OLD+SEEN]; sh=(F/U.median()[F.index]).dropna(); print("fresh with fund",len(A),"without",len(W),"| biggest fund share",sh.sort_values(ascending=False).head(12).round(2).to_dict())
    for lab,e in (("out 09:35",("C",930)),("out 09:30 open",("O",930)),("out 10:00",("C",955)),("out next close",("C",1555))):
        r,late,bad=trades(P,C,e); print(f"\n{lab} (dropped {bad} wild gaps)"); show("our 13",r,OLD); show("FRESH WITH FUND",r,A); show("fresh WITHOUT fund",r,W); q=sh[[a for a in A if a in sh]].rank(pct=True); show("  big funds (top third)",r,q[q>2/3].index); show("  small funds (bottom third)",r,q[q<=1/3].index)
        if e==("C",930): r0=r
    r3,_,_=trades(P,C,("C",930),th=.03); r8,_,_=trades(P,C,("C",930),th=.08); print(); show("fresh with fund, 3%+",r3,A); show("fresh with fund, 8%+",r8,A); show("without, 8%+",r8,W)
    z=r0[[a for a in A if a in r0]].stack(); print("months",{k:round(v*1e4,1) for k,v in z.groupby(z.index.get_level_values(0).strftime("%b")).mean().items()}); z=r0[[a for a in A if a in r0]]; pd.to_pickle(dict(r=r0,A=A,W=W,sh=sh),"/tmp/l7.pkl")
