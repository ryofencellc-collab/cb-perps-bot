"""Rounds A and B of reports/gold_structural_prereg.md, on real minute prices (Dukascopy bid) checked against daily closes."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from gold_structural import *
sys.path.insert(0, R)
from bot import gold
def px(inst):
    m=gold.load_m1(data_dir=f"{R}/gx",pattern=f"{inst}_m1_*.csv.gz"); et=pd.DatetimeIndex(m.et); m=m.assign(day=et.normalize(),mi=et.hour*60+et.minute,sp=m.h-m.l)
    m=m[(m.mi>=570)&(m.mi<=960)]; f=lambda lo,hi,first=True: (lambda q:(q.o.groupby(q.day).first() if first else q.c.groupby(q.day).last()))(m[(m.mi>=lo)&(m.mi<=hi)])
    d=pd.DataFrame(dict(p931=f(571,575),p935=f(575,580),p1000=f(600,605),p1540=f(935,940,False),p1558=f(945,958,False),p930=f(570,574))); return d
def rp(nm,x):
    x=x.dropna(); f=lambda z:f"{z.mean()*1e4:+.1f}bp t {z.mean()/z.std()*sqrt(len(z)):.1f}" if len(z)>20 else "-"
    y=(1+x).groupby(x.index.year).prod()-1; e=(1+x).cumprod()
    print(f"{nm:38s} n{len(x)} all {f(x)} | to 22 {f(x[:'2022'])} | 23-26 {f(x['2023':])} | yr {(e.iloc[-1]**(252/len(x))-1)*100:+.0f}% drop {(e/e.cummax()-1).min()*100:.0f}% up {(y>0).sum()}/{len(y)} 2025 {y.get(2025,0)*100:+.0f}% 2026 {y.get(2026,0)*100:+.0f}%")
if __name__=="__main__":
    P={k:px(k) for k in ("gdxususd","gldususd","gdxjususd")}
    for k,t in (("gdxususd","GDX"),("gldususd","GLD"),("gdxjususd","GDXJ")):
        d=P[k]; y=y1(t); j=d.join(y[["open","close","adj close"]],how="inner"); print(t,d.index[0].date(),d.index[-1].date(),len(d),"median gap vs official close %.2f%%, official open vs 09:31 bias %+.1f bp"%(((j.p1558/j.close-1).abs().median()*100),((j.open/j.p931-1)).median()*1e4))
        # drop days where minute price and official close disagree (splits/bad data)
        ok=(j.p1558/j.close-1).abs()<.02; j=j[ok]; nx=j.shift(-1); near=(pd.Series(j.index,index=j.index).shift(-1)-pd.Series(j.index,index=j.index)).dt.days<=5
        div=((y["adj close"]/y["adj close"].shift(1))/(y.close/y.close.shift(1))-1).reindex(j.index).clip(lower=0).where(lambda z:z>.0005,0).shift(-1).fillna(0)
        c_=.0003 if t!="GLD" else .0002
        for lab,col in (("09:31","p931"),("09:35","p935"),("10:00","p1000")):
            nt=(nx[col]/j.p1558-1+div).where(near); dy=j.p1558/j[col]-1
            rp(f" {t} night to {lab}, no cost",nt); rp(f" {t} day short from {lab}, no cost",-dy)
            if lab=="09:31":
                rp(f" {t} BOTH after cost",(nt-c_).fillna(0)+(-dy.shift(-1)-c_).fillna(0))
                up=P["gldususd"]; s=(up.p1540>up.p930).reindex(j.index).fillna(False); rp(f" {t} forum filter, both, after cost",((nt-c_)+(-dy.shift(-1)-c_))[s])
        if t=="GDX": rp(" using official open (the mirage)",(y.open.shift(-1)/y.close-1)['2015':])
    print("\nB. miners vs gold, fade 2-sigma gaps")
    a=y1("GDX")["adj close"].pct_change(); b=y1("GLD")["adj close"].pct_change().reindex(a.index); be=(a.rolling(60).cov(b)/b.rolling(60).var()).shift(1); sp=a-be*b
    for N in (5,10,20):
        z=sp.rolling(N).sum()/(sp.rolling(120).std()*sqrt(N)); pos=[];p=0;age=0
        for v in z.values:
            if p and (p*v>=0 or age>=2*N): p=0   # reverted or too old
            if not p and v==v and abs(v)>2: p=-int(np.sign(v)); age=0
            age+=1; pos.append(p)
        pos=pd.Series(pos,index=z.index); w=(pos.shift(1)*sp-pos.diff().abs()*(.00015+.0001*be.fillna(1).abs())); 
        for nm,q in (("",w),(" pre-2015",w[:'2014'])): rp(f" {N}-day spread fade{nm}",q.iloc[200:] if nm=="" else q)
