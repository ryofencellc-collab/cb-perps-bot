import sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from math_grade import alpha, sh, R
import numpy as np, pandas as pd
P=pd.read_csv(f"{R}/wd/wide.csv.gz",index_col=0,parse_dates=True); lv=pd.read_csv(f"{R}/wd/lev.csv.gz",index_col=0,parse_dates=True); r=P.SPY.pct_change().dropna()*100; v2=r**2; v=pd.read_csv(f"{R}/data/VIX_1d.csv.gz",index_col=0); v.index=pd.to_datetime(v.index,utc=True).tz_localize(None).normalize(); vx=v[[c for c in v if c.lower().startswith("close")][0]].reindex(r.index).ffill()
X=pd.concat([np.log(v2.rolling(k).mean()+1e-4) for k in (2,5,22,66)],axis=1); X["d"]=np.log((v2*(r<0)).rolling(5).mean()+.02); X["v"]=np.log(vx); X["c"]=1.; y=np.log(v2[::-1].rolling(21).mean()[::-1].shift(-1)+.02); f=pd.Series(np.nan,index=r.index)
for q in range(2009,2027): t=pd.concat([X,y.rename("y")],axis=1)[:str(q-1)].iloc[:-21].dropna(); A,b=t.iloc[:,:-1].values,t.y.values; w=np.linalg.lstsq(A,b,rcond=None)[0]; s2=(b-A@w).var(); k=r.index.year==q; f[k]=np.exp(X[k].values@w+s2/2)*252
prem=vx**2-f; med=prem.rolling(500,min_periods=250).median(); sd=prem.rolling(500,min_periods=250).std(); q=lv.VIXY.pct_change(fill_method=None).reindex(r.index); size=(.20/(q.rolling(60).std()*252**.5)).clip(upper=1); m=r/100
S={"V1":pd.Series(np.where(prem<0,1.,np.where(prem>med,-1.,0.)),index=r.index),"V2":-(prem/sd).clip(-2,2)/2}
print("PART 6: premium positive on %.0f%% of days"%((prem["2012":]>0).mean()*100))
for n,s in S.items():
    w=(s*size).shift(2).fillna(0); x=(w*q-w.diff().abs()*5e-4-w.clip(upper=0).abs()*.06/252)["2012":].fillna(0); e=(1+x).cumprod(); a=lambda p,z:alpha(x[p:z].values,m[p:z].values)[0]; print(f"  {n}: ROI {(e.iloc[-1]**(252/len(x))-1)*100:+.1f}% per risk {sh(x):.2f} drop {(e/e.cummax()-1).min()*100:.0f}% alpha t {a('2012','2026'):+.1f} | 12-16 {a('2012','2016'):+.1f} 17-21 {a('2017','2021'):+.1f} 22-26 {a('2022','2026'):+.1f} | 2026 {((1+x['2026':]).prod()-1)*100:+.1f}% | long share {(w['2012':]>0).mean():.0%} short {(w['2012':]<0).mean():.0%} | long side {x[w['2012':]>0].mean()*1e4:+.1f} short side {x[w['2012':]<0].mean()*1e4:+.1f} bp a day")
from two_shifts import parts
p=parts("qqqususd")["2017-03":]; T=(1+p.day)*(1+p.night)-1; print("PART 7 after a loss minus after a win, bp"); r_=np.random.default_rng(2)
def df(z,sig,a,b): k=sig.shift(1)[a:b]; z=z[a:b]; u,w=z[k<0],z[k>0]; d=u.mean()-w.mean(); return d*1e4,d/np.sqrt(u.var()/len(u)+w.var()/len(w))
for n,z in (("whole",T),("day part",p.day),("night part",p.night)): print("  ",n," | ".join(f"{a}-{b} {d:+.1f} (t {t:+.1f})" for a,b in (("2017","2021"),("2022","2026"),("2017","2026")) for d,t in [df(z,T,a,b)]))
def sized(z): s=np.where(z.shift(1)<0,1.5,.75); s=s/s.mean(); return z*s
for a,b in (("2017","2021"),("2022","2026")): z=T[a:b]; sf=np.mean([sh(sized(pd.Series(r_.permutation(z.values))))-sh(z) for _ in range(300)]); print(f"   sizing {a}-{b}: per risk {sh(z):.2f} -> {sh(sized(T)[a:b]):.2f} | shuffled days change {sf:+.2f}")
