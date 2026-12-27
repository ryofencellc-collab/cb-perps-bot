import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from gold_batch import *
yr=lambda q:(1+q).groupby(q.index.year).prod()-1
j=yr(r[ix.month==1].dropna()); print("January by year %:",(j*100).round(1).to_dict(),"up",(j>0).sum(),"/",len(j),"avg %.1f%%"%(j.mean()*100))
mo=(1+r).resample("ME").prod()-1; print("avg month % :",(mo.groupby(mo.index.month).mean()*100).round(1).to_dict())
rng=np.random.default_rng(1); M=mo.dropna(); best=[]
for _ in range(5000):
    z=rng.permutation(M.values); q=pd.Series(z).groupby(M.index.month).agg(lambda a:a.mean()/a.std()*sqrt(len(a))); best.append(q.max())
real=(lambda a:a.mean()/a.std()*sqrt(len(a)))(M[M.index.month==1]); print("January t %.1f; chance some month looks this good by luck: %.0f%%"%(real,(np.array(best)>=real).mean()*100))
print("\nBreaking the sized trend rule (25% target)")
E=lambda ks:sum((c>c.shift(k)).astype(float).where(c.shift(k).notna(),.5) for k in ks)/len(ks)
ffd=pd.read_csv(f"{R}/data/macro/fred_DFF.csv"); ffd.columns=["d","r"]; ffd=(pd.to_numeric(ffd.r,errors="coerce").set_axis(pd.to_datetime(ffd.d))/100).reindex(pd.date_range("2004-01-01","2026-12-31")).ffill().shift(2).reindex(ix)
def run2(pos,cost=1e-4,lag=1,week=False,capb=.015):
    pos=pos.fillna(0)
    if week: pos=pos.where(ix.dayofweek==4).ffill().fillna(0)
    cash=1-pos; return (pos.shift(lag)*r+cash.shift(lag).clip(lower=0)*(ffd-.003).clip(lower=0)/252+cash.shift(lag).clip(upper=0)*(ffd+capb)/252-pos.diff().abs().shift(lag-1)*cost).iloc[251:]
def o2(nm,q):
    e=(1+q).cumprod(); y=yr(q); cg=lambda z:((1+z).prod()**(252/len(z))-1)*100; xs=q-ffd.reindex(q.index)/252
    print(f"  {nm:32s} ROI {cg(q):5.1f} [{cg(q[:'2014']):.0f}|{cg(q['2015':'2022']):.0f}|{cg(q['2023':]):.0f}] Sharpe {xs.mean()/xs.std()*sqrt(252):.2f} drop {(e/e.cummax()-1).min()*100:.0f}% 2026 {y[2026]*100:+.0f}%")
ev=r.ewm(span=30).std()*sqrt(252); L=(.25/ev).clip(upper=2); KS=(20,60,120,250)
o2("hold GLD",run2(pd.Series(1.,index=ix))); o2("base",run2(E(KS)*L)); o2("a day late",run2(E(KS)*L,lag=2)); o2("weekly rebalance (Fridays)",run2(E(KS)*L,week=True)); o2("costs x5",run2(E(KS)*L,cost=5e-4)); o2("max 1x, never borrow",run2((E(KS)*L).clip(upper=1))); o2("max 1.5x",run2((E(KS)*L).clip(upper=1.5)))
for ks in ((20,),(60,),(120,),(250,),(40,90,180),(60,120,250)): o2(f"trend days {ks}",run2(E(ks)*L))
o2("short instead of cash (60/120/250)",run2((2*E((60,120,250))-1)*L)); 
# matched risk vs hold
b=run2(E(KS)*L); H_=run2(pd.Series(1.,index=ix)); k=pd.concat([b,H_],axis=1).dropna(); B=20;w=[]
for _ in range(4000):
    i=rng.integers(0,len(k)-B,len(k)//B); z=np.concatenate([k.values[a:a+B] for a in i]); w.append((np.log1p(z).sum(0)*252/len(z)))
w=np.array(w); print("  chance its ROI truly beats holding: %.0f%%; 5-year chance of losing money: "%((w[:,0]>w[:,1]).mean()*100),end="")
l5=[np.log1p(np.concatenate([b.values[a:a+B] for a in rng.integers(0,len(b)-B,63)])).sum()<0 for _ in range(4000)]; l1=[np.log1p(np.concatenate([b.values[a:a+B] for a in rng.integers(0,len(b)-B,13)])).sum()<0 for _ in range(4000)]; print("%.0f%%, 1-year %.0f%%"%(np.mean(l5)*100,np.mean(l1)*100))
print("\nTwo-sided version, honest retail short costs (no interest on short proceeds, 1% borrow)")
def ls(ks,tv,cap):
    pos=((2*E(ks)-1)*(tv/ev).clip(upper=cap)).fillna(0); ch=1-pos; return (pos.shift(1)*r+ch.shift(1).clip(0,1)*(ffd-.003).clip(lower=0)/252+ch.shift(1).clip(upper=0)*(ffd+.015)/252-pos.shift(1).clip(upper=0).abs()*.01/252-pos.diff().abs()*1e-4).iloc[251:]
for tv,cap in ((.15,1),(.15,2),(.25,1),(.25,2)): o2(f"long/short {tv:.0%} max {cap}x",ls((60,120,250),tv,cap)); o2(f"  long/cash {tv:.0%} max {cap}x",run2(E(KS)*(tv/ev).clip(upper=cap)))
print("now: 60/120/250 up?",[bool(c.iloc[-1]>c.iloc[-1-k]) for k in KS],"swing %.0f%%"%(ev.iloc[-1]*100),"long/cash 25%% position %.2fx = $%.0f of $10k"%((E(KS)*L).iloc[-1],(E(KS)*L).iloc[-1]*1e4))
q=run2(E(KS)*L); y=yr(q); print("long/cash 25% by year:",(y*100).round(0).astype(int).to_dict())
