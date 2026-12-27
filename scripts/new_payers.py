import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from printers_stocks import *
M0=MEM.shift(1).fillna(False).astype(bool)
def w(sig,n=25,ok=None):
    s=sig.where(M0 if ok is None else M0&ok); a=(s.rank(axis=1,ascending=False)<=n)/n; b=(s.rank(axis=1)<=n)/n; return a.astype(float),b.astype(float)
def pay(W,ret,c,rt=True):
    """W set before the leg, held for one leg, in and out"""
    L=W.clip(lower=0).sum(axis=1); S=-W.clip(upper=0).sum(axis=1); return (W*ret).sum(axis=1)-(L+S)*2*c-S*.01/252
FOMC="2016-01-27 2016-03-16 2016-04-27 2016-06-15 2016-07-27 2016-09-21 2016-11-02 2016-12-14 2017-02-01 2017-03-15 2017-05-03 2017-06-14 2017-07-26 2017-09-20 2017-11-01 2017-12-13 2018-01-31 2018-03-21 2018-05-02 2018-06-13 2018-08-01 2018-09-26 2018-11-08 2018-12-19 2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11 2020-01-29 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16 2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15 2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14 2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13 2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18 2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10 2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09".split()
def stock(c):
    B={}; no=ON.where(~bad); di=ID.where(~bad); a,b=w(no.rolling(60,min_periods=50).mean().shift(1)); B["N1 night people"]=pay(a,ON,c); B["N2 night L-S"]=pay(a-b,ON,c); dn=a-b
    a,b=w(di.rolling(60,min_periods=50).mean().shift(1)); B["N3 day people L-S"]=pay(a-b,ID,c); B["N4 tug of war day"]=pay(-dn,ID,c)
    a,b=w(ON.where(ON!=0)); B["N5 gap flip"]=pay(b-a,ID,c); a,b=w(R1.where(~bad).shift(1)); B["N6 one-day flip, night"]=pay(b-a,ON,c); W=b-a; B["N7 one-day flip, full day"]=(W*(R1.where(~bad).fillna(0))).sum(axis=1)-W.diff().abs().sum(axis=1)*c-.01/252
    return B
def crypto(c):
    B={}; P={}
    for s in ("BTC","ETH"): d=pd.read_csv(f"{ROOT}/data/{s}-USD_1h.csv.gz"); P[s]=pd.Series(d.close.values,index=pd.to_datetime(d.iloc[:,0],utc=True)+pd.Timedelta(hours=1)); P[s]=P[s][~P[s].index.duplicated()]
    px=pd.DataFrame(P).ffill(limit=3); et=px.index.tz_convert("America/New_York"); fr=px[(et.dayofweek==4)&(et.hour==16)]; su=px[(et.dayofweek==6)&(et.hour==18)]; di=lambda t:pd.DatetimeIndex(t.index.tz_convert("America/New_York").date)
    fr.index=di(fr); su.index=di(su)-pd.Timedelta(days=2); r=(su/fr-1).dropna(how="all"); mo=np.sign(fr/fr.shift(1)-1).reindex(r.index); B["N10 weekend trend"]=((mo*r).mean(axis=1)-2*c-.1*2/365); B["N11 weekend long"]=r.mean(axis=1)-2*c-.1*2/365
    a=px[px.index.hour==21]; b=px[px.index.hour==23]; a.index=a.index.normalize().tz_localize(None); b.index=b.index.normalize().tz_localize(None); B["N12 21-23 UTC"]=(b/a-1).mean(axis=1).dropna()-2*c
    H=px.copy(); day=H.index.normalize(); O=H.groupby(day-pd.Timedelta(0)).transform("first"); mv=(H/O-1).abs(); out=[]
    for s in px:
        T=H[s].unstack if 0 else pd.DataFrame({"p":H[s].values,"d":(H.index-pd.Timedelta(hours=0)).normalize(),"h":H.index.hour}).pivot_table(index="d",columns="h",values="p"); op=T[0]; m=(T.div(op,axis=0)-1).abs(); sg=m.rolling(14).mean().shift(1); cl=T[23]; pc=T[0]; sd=T[0].pct_change().rolling(14).std().shift(1); lv=(.02/sd).clip(upper=1.); r=pd.Series(0.,index=T.index); p=pd.Series(0.,index=T.index)
        for h in range(2,23):
            w_=pd.Series(np.where(T[h]>op*(1+sg[h]),1.,np.where(T[h]<op*(1-sg[h]),-1.,0.)),index=T.index); r-=(w_-p).abs()*c; p=w_; r+=p*(T[h+1]/T[h]-1).fillna(0)
        r-=p.abs()*c; out.append((r*lv).tz_localize(None))
    B["N13 noise area crypto"]=pd.concat(out,axis=1).mean(axis=1).dropna(); return B
def cal():
    B={}
    for t in ("QQQ","SPY"):
        q=WD[t].pct_change(); s=pd.Series(IX,index=IX); g=[IX.year,IX.month]; e=s.groupby(g).cumcount(ascending=False); b=s.groupby(g).cumcount(); k=(e==0)|(b<=2); B[f"N8 turn of month {t}"]=q.where(k,0)-(k.astype(int).diff().abs().fillna(0))*2e-4; B[f"N9 Fed day {t}"]=q.where(IX.isin(pd.to_datetime(FOMC)),0)-4e-4*IX.isin(pd.to_datetime(FOMC))
    return B
def row(k,s):
    s=s["2016":].dropna(); n=252 if len(s)>1000 else 52; f=n if not (len(s)>3500) else 365; sh=lambda z:z.mean()/z.std()*np.sqrt(f) if len(z)>10 and z.std()>0 else np.nan; y=((1+s).groupby(s.index.year).prod()-1)*100; e=(1+s).cumprod(); a=s[s!=0]
    return dict(idea=k,ROI=((1+s).prod()**(f/len(s))-1)*100,drop=(e/e.cummax()-1).min()*100,risk=sh(s),t=s.mean()/s.std()*np.sqrt(len(s)),bp=a.mean()*1e4,r16_20=sh(s[:"2020"]),r21_23=sh(s["2021":"2023"]),r24_26=sh(s["2024":]),y25=y.get(2025),y26=y.get(2026))
if __name__=="__main__":
    for lab,cs,cc in (("NORMAL COST",2e-4,6e-4),("STRESS",5e-4,12e-4)):
        A={**stock(cs),**(cal() if lab[0]=="N" else {}),**crypto(cc)}; print(lab); print(pd.DataFrame([row(k,s) for k,s in A.items()]).round(2).to_string(index=False))
        if lab[0]=="N": pd.to_pickle(A,"/tmp/new.pkl")
