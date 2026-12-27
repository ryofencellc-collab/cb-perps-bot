import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from gold_eastwest import *
pd.set_option("display.width", 220)
def tt(s): s=s.dropna(); return round(s.mean()/s.std()*np.sqrt(len(s)),2)
def alld(d, cost_bp=None):
    bp=(d.p/d.b*1e4).dropna().groupby(level=0).sum().reindex(D).fillna(0); return bp
def ann(bp): return round(bp.mean()/bp.std()*np.sqrt(252),2)
def golden(h1=(9,30),h2=(15,40),cost=.35,cond="up"):
    a=pd.Series(at(E(*h1)),index=D); b=pd.Series(at(E(*h2)),index=D)
    day=b-a; sel={"up":day>0,"down":day<0,"all":day.notna()}[cond]
    nx=a.shift(-1); nb=b.shift(-1)
    return pd.DataFrame(dict(on=((nx-b-cost)/b*1e4)[sel], dayshort=((nx-nb-cost)/nx*1e4)[sel]))
print("G. Golden legs (bps per trade)")
for cost in (0,.35):
    for cond in ("up","down","all"):
        g=golden(cost=cost,cond=cond)
        for leg in g:
            s=g[leg]; print(f" cost {cost} after US {cond:4s} {leg:9s} n={s.count()} mean {s.mean():+.2f} t {tt(s)} | 15-22 {s[:'2022'].mean():+.2f} 23-26 {s['2023':].mean():+.2f}")
g=golden(); y=(g.on.fillna(0)+g.dayshort.fillna(0)); print(" by year, % on 1x:", (y.groupby(y.index.year).sum()/100).round(1).to_dict())
yo=(g.on/100).groupby(g.index.year).sum().round(1).to_dict(); print(" overnight leg only:",yo)
print(" nudged times (net total bps/trade-day, all / 23-26):")
for h1 in ((8,30),(9,0),(9,30),(10,0)):
    print("  ",h1,[f"{h2}: {golden(h1,h2).sum(axis=1,min_count=2).mean():+.1f}/{golden(h1,h2).sum(axis=1,min_count=2)['2023':].mean():+.1f}" for h2 in ((14,40),(15,10),(15,40),(16,10))])
print("\nH. Session trend")
R=pd.DataFrame(dict(asia=X.asia/X.a0,eur=X.eur/pd.Series(pe,index=D),us=X.us/X.u0)); base=pd.DataFrame(dict(asia=X.a0,eur=pd.Series(pe,index=D),us=X.u0))
H={}
for N in (20,60,120):
    sg=np.sign(R.fillna(0).rolling(N).sum()).shift(1)
    for cost in (0,.35):
        net=(sg*R-cost/base)*1e4
        tot=net.sum(axis=1); H[(N,cost)]=tot
        print(f" N={N} cost {cost}: per leg {net.mean().round(2).to_dict()} total Sharpe {ann(tot)} | 15-22 {ann(tot[:'2022'])} 23-26 {ann(tot['2023':])} | by yr % {(tot.groupby(tot.index.year).sum()/100).round(0).to_dict()}")
print("\nI. Trend variants on daily closes, 1x cap 2, net 0.35 per side-change")
r=cl.pct_change(); vol=r.ewm(span=30).std().shift(1)*np.sqrt(252); lev=(.15/vol).clip(upper=2)
def pos_ret(pos): 
    pos=pos.fillna(0); return pos*r-pos.diff().abs().fillna(0)*(.35/2)/cl
sg={L:np.sign(cl-cl.shift(L)).shift(1) for L in (20,60,120,250)}
V={"60d fixed 1x":pos_ret(sg[60]),"60d sized":pos_ret(sg[60]*lev),"blend sized":pos_ret(sum(sg.values())/4*lev)}
don=pd.Series(np.nan,index=D); don[cl>=cl.rolling(55).max()]=1; don[cl<=cl.rolling(55).min()]=-1; V["55d breakout sized"]=pos_ret(don.ffill().shift(1)*lev)
V["buy&hold sized"]=pos_ret(lev)
for k,s in V.items():
    s=s.dropna(); e=(1+s).cumprod(); print(f" {k:20s} yearly {((e.iloc[-1])**(252/len(s))-1)*100:.1f}% Sharpe {ann(s)} | 15-22 {ann(s[:'2022'])} 23-26 {ann(s['2023':])} maxdrop {((e/e.cummax()-1).min()*100):.0f}% 2026 {((1+s['2026':]).prod()-1)*100:+.0f}%")
gd=(golden().on.fillna(0)+golden().dayshort.fillna(0))/1e4
print("\ncorrelation golden vs trend blend:",round(gd.corr(V['blend sized']),2))
