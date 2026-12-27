import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from gold_structural import *
d=y1("GLD"); c,o,h,l,v=d.close,d.open,d.high,d.low,d.volume; r=c.pct_change(); fwd=lambda k:(c.shift(-k)/c-1); ix=c.index
gdx=y1("GDX").close.reindex(ix); slv=y1("SLV").close.reindex(ix); ief=pd.read_csv(f"{R}/data/IEF_1d.csv.gz",parse_dates=["date"]).set_index("date").adj_close.reindex(ix).ffill()
spy=pd.read_csv(f"{R}/data/SPY_1d.csv.gz",parse_dates=["date"]).set_index("date").adj_close.reindex(ix).ffill()
vix=pd.read_csv(f"{R}/data/macro/fred_VIXCLS.csv"); vix.columns=["d","x"]; vix=pd.to_numeric(vix.x,errors="coerce").set_axis(pd.to_datetime(vix.d)).reindex(ix).ffill()
dd=r.clip(upper=0).rolling(2).mean().abs(); uu=r.clip(lower=0).rolling(2).mean(); rsi=100*uu/(uu+dd)
s=pd.Series(ix,index=ix); mfe=s.groupby([ix.year,ix.month]).cumcount(ascending=False); mfs=s.groupby([ix.year,ix.month]).cumcount(); vol=r.rolling(20).std(); nxt=s.shift(-1)
S={}
def add(nm,cond,k=1): S[nm]=(cond.reindex(ix).fillna(False).astype(bool),k)
for i,w in enumerate(("Mon","Tue","Wed","Thu","Fri")): add(f"close {w} -> next close",pd.Series(ix.dayofweek==i,index=ix))
for m_ in range(1,13): add(f"month {m_}",pd.Series([x.month==m_ if x==x else False for x in nxt],index=ix))
add("turn of month (last 1 + first 3)",(mfe<=1)|(mfs<=2)); add("mid month",(mfs>=8)&(mfs<=13)); add("before long weekend/holiday",(nxt-s).dt.days.isin([4,5]))
for k in (1,5): 
    add(f"RSI2<10 {k}d",rsi<10,k); add(f"RSI2>90 {k}d",rsi>90,k); add(f"fell 2 sd today {k}d",r<-2*vol.shift(1),k); add(f"rose 2 sd today {k}d",r>2*vol.shift(1),k)
    add(f"3 down days {k}d",(r<0)&(r.shift(1)<0)&(r.shift(2)<0),k); add(f"3 up days {k}d",(r>0)&(r.shift(1)>0)&(r.shift(2)>0),k)
    add(f"new 250d high {k}d",c>=c.rolling(250).max(),k); add(f"new 250d low {k}d",c<=c.rolling(250).min(),k)
    add(f"heavy volume up {k}d",(v>2*v.rolling(20).mean())&(r>0),k); add(f"heavy volume down {k}d",(v>2*v.rolling(20).mean())&(r<0),k)
    add(f"close at day high {k}d",(c-l)/(h-l)>.9,k); add(f"close at day low {k}d",(c-l)/(h-l)<.1,k); add(f"quiet 20d vol {k}d",vol<=vol.rolling(250).quantile(.1),k)
    add(f"stocks -2% {k}d",spy.pct_change()<-.02,k); add(f"VIX>30 {k}d",vix.shift(1)>30,k)
for k in (5,20):
    add(f"miners beat gold 20d {k}d",(gdx/c).pct_change(20)>.05,k); add(f"miners lag gold 20d {k}d",(gdx/c).pct_change(20)<-.05,k); add(f"silver beats gold 20d {k}d",(slv/c).pct_change(20)>.05,k); add(f"silver lags gold 20d {k}d",(slv/c).pct_change(20)<-.05,k)
    add(f"bonds up 20d {k}d",ief.pct_change(20)>.01,k); add(f"bonds down 20d {k}d",ief.pct_change(20)<-.01,k); add(f"gold down 10% in 60d {k}d",c.pct_change(60)<-.10,k); add(f"gold up 10% in 60d {k}d",c.pct_change(60)>.10,k)
def stat(q,k):
    q=q.dropna(); return (q.mean()*1e4/k, q.mean()/q.std()*sqrt(len(q)/k), len(q)) if len(q)>=12 else (np.nan,)*3
rows=[]
for nm,(cd,k) in S.items():
    x=fwd(k)[cd]; ex=x-fwd(k).mean()*0
    a,b,e=stat(x[:"2014"],k),stat(x["2015":"2022"],k),stat(x["2023":],k); rows.append((nm,k,*a,*b[:2],*e[:2],e[2]))
T=pd.DataFrame(rows,columns="pattern k bp0414 t0414 n bp1522 t1522 bp2326 t2326 n2326".split())
if __name__=="__main__":
    print(len(T),"patterns x 2 directions; expected by luck with |t|>2: about %.0f"%(len(T)*.046))
    P=T[T.t0414.abs()>2].copy(); sg=np.sign(P.t0414); P["side"]=np.where(sg>0,"LONG","SHORT"); co=2/P.k
    P["net1522"]=sg*P.bp1522-co; P["net2326"]=sg*P.bp2326-co; P["both"]=(P.net1522>0)&(P.net2326>0); print(P.round(1).to_string())
    U=T[(T.t0414*T.t1522>0)&(T.t0414*T.t2326>0)&(T[["t0414","t1522","t2326"]].abs().min(axis=1)>1)]; print("\nsame sign with |t|>1 in every period (for information):"); print(U.round(1).to_string())
    U.to_csv(f"{R}/reports/gold_batch_consistent.csv",index=False)
    # H
    ff=pd.read_csv(f"{R}/data/macro/fred_DFF.csv"); ff.columns=["d","r"]; ff=(pd.to_numeric(ff.r,errors="coerce").set_axis(pd.to_datetime(ff.d))/100).reindex(pd.date_range("2004-01-01","2026-12-31")).ffill().shift(2).reindex(ix)
    ens=sum((c>c.shift(k)).astype(float).where(c.shift(k).notna(),.5) for k in (20,60,120,250))/4; ev=r.ewm(span=30).std()*sqrt(252)
    def run(pos):
        pos=pos.fillna(0); cash=(1-pos); q=pos.shift(1)*r+cash.shift(1).clip(lower=0)*(ff-.003).clip(lower=0)/252+cash.shift(1).clip(upper=0)*(ff+.015)/252-pos.diff().abs()*1e-4; return q.iloc[251:]
    def out(nm,q):
        e=(1+q).cumprod(); y=(1+q).groupby(q.index.year).prod()-1; xs=q-(ff.reindex(q.index)/252); cg=lambda z:((1+z).prod()**(252/len(z))-1)*100
        print(f"{nm:34s} ROI {cg(q):5.1f}%/yr [05-14 {cg(q[:'2014']):.0f} | 15-22 {cg(q['2015':'2022']):.0f} | 23-26 {cg(q['2023':]):.0f}] Sharpe {xs.mean()/xs.std()*sqrt(252):.2f} worst drop {(e/e.cummax()-1).min()*100:.0f}% worst yr {y.min()*100:.0f}% up {(y>0).sum()}/{len(y)} 2025 {y[2025]*100:+.0f}% 2026 {y[2026]*100:+.0f}% | $10k since {q.index[0].year}: ${e.iloc[-1]*1e4:,.0f}")
    print("\nH."); out("hold GLD",run(pd.Series(1.,index=ix)))
    for tv in (.10,.15,.20,.25,.30): out(f"trend share, {tv:.0%} swings, max 2x",run(ens*(tv/ev).clip(upper=2)))
    out("trend share, no sizing, max 1x",run(ens)); out("sizing only 15%, no trend",run((.15/ev).clip(upper=2)))
    print("today: trend share %.2f, gold swing %.0f%%, position at 15%% target %.2fx, Fed funds %.2f%%"%(ens.iloc[-1],ev.iloc[-1]*100,(ens*.15/ev).iloc[-1],ff.iloc[-1]*100))
