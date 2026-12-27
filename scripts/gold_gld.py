"""GLD: overnight-after-up-day (N) + 60-day trend long/short (T). See reports/gold_eastwest_prereg.md round 4."""
import os, sys
import numpy as np, pandas as pd
ROOT=os.path.join(os.path.dirname(__file__),".."); pd.set_option("display.width",220); rng=np.random.default_rng(7)
g=pd.read_csv(f"{ROOT}/data/GLD_1d.csv.gz",parse_dates=["date"]).set_index("date"); o,c=g.open,g.close
ff=pd.read_csv(f"{ROOT}/data/macro/fred_DFF.csv"); ff.columns=["d","r"]
ff=(pd.to_numeric(ff.r,errors="coerce").set_axis(pd.to_datetime(ff.d))/100).reindex(pd.date_range("2004-01-01","2026-12-31")).ffill().shift(2).reindex(g.index)
r=c.pct_change(); vol=r.ewm(span=30).std()*np.sqrt(252); lev=(.15/vol).clip(upper=2).where(r.expanding().count()>=30)
on=o.shift(-1)/c-1; day=c/o-1                    # on: this close -> next open
up=(c>o)
def run(cost=1.0,look=60,use="NT",sig=None,L=lev):
    cb=cost/1e4; s=up if sig is None else sig
    t=(np.sign(c-c.shift(look))*L).fillna(0) if "T" in use else pd.Series(0.,index=c.index)   # decided at close, held to next close
    n=(L.where(s,0.)).fillna(0) if "N" in use else pd.Series(0.,index=c.index)
    nite=t+n; rest=t                                # net position overnight, then next day session
    dn=(o.shift(-1)/c-1); dd=(c.shift(-1)/o.shift(-1)-1)
    turn=(nite-t.shift(1).fillna(0)).abs()+(rest-nite).abs()
    days=pd.Series(g.index,index=g.index).shift(-1).sub(pd.Series(g.index,index=g.index)).dt.days.fillna(1)
    fin=(nite.abs().where(nite<0,0)*.01+(nite-1).clip(lower=0)*(ff+.015))*days/365
    p=(nite*dn+rest*dd*(1+dn)-turn*cb/2-fin); p.index=g.index; return p.shift(1).dropna().iloc[62:], nite
sh=lambda z: z.mean()/z.std()*np.sqrt(252) if len(z) else np.nan
def st(p,nm,show=True):
    e=(1+p).cumprod(); y=(1+p).groupby(p.index.year).prod()-1; a=e.iloc[-1]**(252/len(p))-1
    print(f"{nm:30s} yearly {a*100:5.1f}% Sharpe {sh(p):.2f} [05-14 {sh(p[:'2014']):.2f} | 15-22 {sh(p['2015':'2022']):.2f} | 23-26 {sh(p['2023':]):.2f}] drop {(e/e.cummax()-1).min()*100:.0f}% up {(y>0).sum()}/{len(y)} 2026 {y[2026]*100:+.1f}%"); return y
if __name__=="__main__":
    print("Raw GLD legs, bps, no cost")
    for a,b in (("2004","2014"),("2015","2022"),("2023","2026"),("2026","2026")):
        f=lambda z:(z.dropna()[a:b]); t=lambda z:f(z).mean()/f(z).std()*np.sqrt(len(f(z)))
        u=on.where(up); d=on.where(~up); print(f" {a}-{b}: night after up {f(u).mean()*1e4:+.1f} (t {t(u):.1f}, n {len(f(u))}) | night after down {f(d).mean()*1e4:+.1f} (t {t(d):.1f}) | day session {f(day).mean()*1e4:+.1f} (t {t(day):.1f})")
    u=on.where(up).dropna(); print(" all: night after up t=%.2f"%(u.mean()/u.std()*np.sqrt(len(u))))
    for cost in (1,2,3):
        print("\nCost",cost,"bp per round trip")
        for use,nm in (("N","N overnight"),("T","T trend"),("NT","COMBO")): y=st(run(cost,use=use)[0],nm)
        if cost==1: print("   combo by year:",(y*100).round(0).astype(int).to_dict())
    bh=(lev.shift(1)*r).dropna().iloc[62:]; st(bh,"buy & hold sized"); st(r.dropna().iloc[62:],"buy & hold GLD 1x")
    print("\nTrend length changed, combo:")
    for k in (20,40,60,90,120,250): st(run(1,look=k)[0],f" {k}d")
    v=on.dropna(); k=int(up.sum()); real=u.mean(); z=np.array([rng.choice(v.values,k,replace=False).mean() for _ in range(5000)]); print("random nights as good:",(z>=real).mean())
    # beta/alpha to gold
    p=run(1)[0]; x=pd.concat([p,r],axis=1).dropna(); x.columns=["p","r"]; b=x.p.cov(x.r)/x.r.var(); al=x.p-b*x.r; print(f"combo beta to gold {b:.2f}, extra yearly return beyond gold {al.mean()*252*100:.1f}% (t {al.mean()/al.std()*np.sqrt(len(al)):.2f})")
    for nm,q in (("all years",p),("2015 on",p['2015':])):
        w=q.values;R=[]
        for _ in range(5000):
            i=rng.integers(0,len(w)-20,13); s=np.concatenate([w[j:j+20] for j in i])[:252]; e=np.cumprod(1+s); R.append((e[-1]-1,(e/np.maximum.accumulate(np.r_[1,e])[1:]-1).min()))
        R=np.array(R); print(f"$10k next year from {nm}: middle ${np.median(R[:,0])*1e4:.0f}, losing-year chance {(R[:,0]<0).mean()*100:.0f}%, bad year (1 in 20) ${np.quantile(R[:,0],.05)*1e4:.0f}, typical worst dip {np.median(R[:,1])*100:.0f}%")
    m26=(1+p['2026']).groupby(p['2026'].index.month).prod()-1; print("2026 by month %:",(m26*100).round(1).to_dict())
    print("now: lev %.2f trend %+d up-day %s close %.2f"%(lev.iloc[-1],np.sign(c.iloc[-1]-c.iloc[-61]),up.iloc[-1],c.iloc[-1]))
