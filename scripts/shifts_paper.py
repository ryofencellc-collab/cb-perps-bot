"""Paper run of TWO SHIFTS on QQQ. No broker, no real money. Runs after each US close on GitHub Actions.
Each day's minute file is written once and never changed; results are recomputed from them with the backtest's own code."""
import os, sys, glob, datetime as dt
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); from two_shifts import run, lev
R=os.path.join(os.path.dirname(__file__),".."); P=f"{R}/paper/shifts"; START="2026-12-28"; NY=ZoneInfo("America/New_York")
def fetch():
    os.makedirs(f"{P}/min",exist_ok=True)
    import yfinance as yf
    now=dt.datetime.now(NY); new=0
    for k in range(4):
        b=now.date()+dt.timedelta(days=1)-dt.timedelta(days=7*k); a=b-dt.timedelta(days=7)
        if (now.date()-a).days>29: a=now.date()-dt.timedelta(days=29)
        try: d=yf.download("QQQ",start=str(a),end=str(b),interval="1m",auto_adjust=False,progress=False,multi_level_index=False)
        except Exception as e: print(e); continue
        if d is None or not len(d): continue
        d=d.rename(columns=str.lower); d.index=pd.to_datetime(d.index).tz_convert(NY); 
        for day,x in d.groupby(d.index.date):
            f=f"{P}/min/{day}.csv.gz"; mi=x.index.hour*60+x.index.minute-570; x=x[(mi>=0)&(mi<390)]
            if os.path.exists(f) or (day==now.date() and now.hour*60+now.minute<16*60+15) or len(x)<200: continue
            x=x.assign(m=(x.index.hour*60+x.index.minute-570))[["m","open","high","low","close","volume"]].round(4); x.to_csv(f,index=False); new+=1
        if len(glob.glob(f"{P}/min/*"))>24: break
    print("new days",new)
def load():
    fs=sorted(glob.glob(f"{P}/min/*.csv.gz")); n=len(fs); O,C,T,V=(np.full((n,390),np.nan) for _ in range(4)); days=pd.DatetimeIndex([os.path.basename(f)[:10] for f in fs])
    for i,f in enumerate(fs): x=pd.read_csv(f); m=x.m.values; O[i,m]=x.open; C[i,m]=x.close; T[i,m]=(x.high+x.low+x.close)/3; V[i,m]=x.volume
    ok=np.isfinite(C[:,:5]).any(1)&np.isfinite(C[:,-30:]).any(1); O,C,T,V,days=O[ok],C[ok],T[ok],V[ok],days[ok]; op=np.array([r[np.isfinite(r)][0] for r in O]); F=pd.DataFrame(C).ffill(axis=1).values; F=np.where(np.isfinite(F),F,op[:,None]); NX=np.c_[np.where(np.isfinite(O[:,1:]),O[:,1:],F[:,:-1]),F[:,-1]]; v=np.nan_to_num(V); s=np.cumsum(v,1); vw=np.cumsum(np.nan_to_num(T)*v,1)/np.where(s>0,s,np.nan); return days,op,F,NX,np.where(np.isfinite(vw),vw,op[:,None])
def book(G,cost=.5e-4):
    d,op,F,NX,vw=G; cl=F[:,-1]; pc=np.r_[np.nan,cl[:-1]]; gap=np.r_[99,(d[1:]-d[:-1]).days]; day=run(G,cap=2.,cost=cost)[1][:,0]; ng=np.where(gap<=5,lev(cl,1.)*(NX[:,1]/pc-1-2*cost),0.); 
    f=pd.read_csv(f"{R}/data/macro/fred_DFF.csv").set_axis(["d","r"],axis=1); rf=(pd.to_numeric(f.r,errors="coerce").set_axis(pd.to_datetime(f.d))/100).ffill().shift(2).reindex(d,method="ffill").values
    d3=run(G,cap=3.,tv=.03,cost=cost)[1][:,0]; l3=np.minimum(1.5,lev(cl,99)*1.5); n3=np.where(gap<=5,l3*(NX[:,1]/pc-1-2*cost)-np.maximum(l3-1,0)*(rf+.015)*gap/365,0.)
    return pd.DataFrame(dict(night=ng,day=day,qqq=cl/pc-1,big_night=n3,big_day=d3),index=d)
def trades(G,i,look=14):
    d,op,F,NX,vw=G; sg=np.abs(F[i-look:i]/op[i-look:i,None]-1).mean(0); pc=F[i-1,-1]; cl=F[:,-1]; L=min(2.,.02/np.std(cl[i-14:i]/cl[i-15:i-1]-1,ddof=1)); p=0;o=[]
    for t in range(29,361,30):
        c=F[i,t]; w=1 if c>max(max(op[i],pc)*(1+sg[t]),vw[i,t]) else -1 if c<min(min(op[i],pc)*(1-sg[t]),vw[i,t]) else 0
        if w!=p: h=570+t+1; o.append(f"{h//60}:{h%60:02d} {('SHORT','FLAT','LONG')[w+1]} at {NX[i,t]:.2f}"); p=w
    return L,o
def main(go=True):
    if go: fetch()
    G=load(); B=book(G); s=B[START:].fillna(0); eq=1e4*((1+s.night)*(1+s.day)).cumprod(); t=["# Two shifts on QQQ: paper run (no real money)\n"]; n=len(s)
    if n:
        c=lambda x:1e4*(1+x).prod(); L,o=trades(G,len(G[0])-1); wk=(eq/eq.shift(1).fillna(1e4)-1).add(1).resample("W-FRI").prod()-1
        t+=[f"Trading day {n} of 60. Last day {s.index[-1].date()}. Started {START} with $10,000.\n","| | Value |","|---|---|",f"| **Two shifts** | **${eq.iloc[-1]:,.0f}** |",f"| Bigger size (day 3x, night 1.5x) | ${c((1+s.big_night)*(1+s.big_day)-1):,.0f} |",f"| Day shift only | ${c(s.day):,.0f} |",f"| Night shift only | ${c(s.night):,.0f} |",f"| Just hold QQQ | ${c(s.qqq):,.0f} |",f"| Worst drop so far | {(eq/eq.cummax().clip(lower=1e4)-1).min()*100:.1f}% |",f"| Weeks up | {(wk>0).sum()} of {len(wk)} |",f"\nLast day: night {s.night.iloc[-1]*100:+.2f}%, day {s.day.iloc[-1]*100:+.2f}% (size {L:.1f}x): "+("; ".join(o) if o else "no trade")]
        s.assign(value=eq).round(6).to_csv(f"{P}/daily.csv")
    else: t+=[f"Starts {START}. History days loaded: {len(G[0])}."]
    t+=["\nRules and marks: `reports/two_shifts_rule.md`."]; open(f"{P}/README.md","w").write("\n".join(t)+"\n"); print("\n".join(t)); print(B.tail(5).round(4).to_string()); print("last session trades",trades(G,len(G[0])-1))
if __name__=="__main__": main("--no-fetch" not in sys.argv)
