"""G1-G3 of reports/newinfo_prereg.md. Runs on GitHub Actions: SqueezeMetrics' public DIX.csv is downloaded, used and discarded (their terms: no re-sharing of the file). Only summary numbers are printed. Source: https://squeezemetrics.com/monitor/dix"""
import io, urllib.request, numpy as np, pandas as pd, yfinance as yf
x=pd.read_csv(io.BytesIO(urllib.request.urlopen(urllib.request.Request("https://squeezemetrics.com/monitor/static/DIX.csv",headers={"User-Agent":"Mozilla/5.0 cb-perps-bot research"}),timeout=60).read()),parse_dates=["date"]).set_index("date"); print("days",len(x),x.index[0].date(),x.index[-1].date(),list(x.columns))
p=pd.read_csv("reports/two_shifts_parts.csv",index_col=0,parse_dates=True); q=yf.download(["SPY","^VIX"],start="2010-01-01",auto_adjust=True,progress=False)["Close"]; spy=q.SPY.pct_change(); vix=q["^VIX"]
sh=lambda z:z.mean()/z.std()*252**.5; tt=lambda z:z.mean()/z.std()*len(z)**.5
rk=lambda s,w=250:s.rolling(w,min_periods=200).rank(pct=True); ix=q.index; pr=lambda s:s.reindex(ix).ffill(limit=3).shift(1).reindex(p.index)      # value known at the prior close
g=pr(rk(x.gex)); neg=pr(x.gex)<0; v=pr(rk(vix)); D=p.day*1e4; E=(("2017","2021"),("2022","2026"),("2017","2026"),("2026","2026"))
def gap(a,b): return a.mean()-b.mean(),(a.mean()-b.mean())/np.sqrt(a.var()/len(a)+b.var()/len(b))
print("\nG1 day shift, bp a day: low-GEX half vs high-GEX half")
for n,z in (("day",D),("night",p.night*1e4)):
    for a,b in E: k=g[a:b]; y=z[a:b]; u,w=y[k<=.5],y[k>.5]; d,t=gap(u,w); print(f"  {n:5s} {a}-{b}: low {u.mean():+.1f} (n {len(u)}) high {w.mean():+.1f} gap {d:+.1f} t {t:+.1f} | per risk low {sh(u):.2f} high {sh(w):.2f}")
for l,k in (("high-VIX days",v>.5),("low-VIX days",v<=.5)): u,w=D[k&(g<=.5)],D[k&(g>.5)]; print(f"  inside {l}: gap %+.1f t %+.1f (n {len(u)}/{len(w)})"%gap(u,w))
u,w=D[v>.5],D[v<=.5]; print("  VIX alone: high minus low %+.1f t %+.1f"%gap(u,w)); u,w=D[neg],D[~neg]; print(f"  GEX below zero (n {len(u)}): gap %+.1f t %+.1f"%gap(u,w)); print("  by fifths of GEX:",[round(D[(g>i/5)&(g<=(i+1)/5)].mean(),1) for i in range(5)])
size=pd.Series(np.where(g<=.5,1.5,.5),index=p.index).where(g.notna(),1.); size/=size.mean(); base=(1+p.day)*(1+p.night)-1; new=(1+p.day*size)*(1+p.night)-1; print("\nG2 day size by GEX (same average size)")
for a,b in E: print(f"  {a}-{b}: per risk {sh(base[a:b]):.2f} -> {sh(new[a:b]):.2f}, $ a week {base[a:b].mean()*5e4:.0f} -> {new[a:b].mean()*5e4:.0f}")
r=np.random.default_rng(0); s=size.values; o=[sh((1+p.day*np.roll(s,k))*(1+p.night)-1) for k in r.integers(60,len(s)-60,2000)]; print("  share of random slides that do as well: %.1f%%"%(100*np.mean(np.array(o)>=sh(new))))
print("\nG3 DIX"); dx=rk(x.dix).reindex(ix).ffill(limit=3); w=((dx>.8)*1.-(dx<.2)*1.).rolling(5).mean().shift(2); z=(w*spy-w.diff().abs()*1e-4)["2012":].fillna(0); m=spy["2012":].fillna(0)
def al(y,m): X=np.c_[np.ones(len(m)),m]; b,*_=np.linalg.lstsq(X,y,rcond=None); e=y-X@b; return b[0]*25200,b[0]/((e@e)/(len(y)-2)*np.linalg.inv(X.T@X)[0,0])**.5
for a,b in (("2012","2016"),("2017","2021"),("2022","2026"),("2026","2026"),("2012","2026")): print(f"  {a}-{b}: %+.1f%% a year beyond the market, t %+.1f"%al(z[a:b].values,m[a:b].values),f"per risk {sh(z[a:b]):.2f}")
n=(p.night*1e4); k=pr(rk(x.dix)); print("  night shift: DIX top half %.1f vs bottom half %.1f bp, gap %+.1f t %+.1f"%(n[k>.5].mean(),n[k<=.5].mean(),*gap(n[k>.5],n[k<=.5])))
