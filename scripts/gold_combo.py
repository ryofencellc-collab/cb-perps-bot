import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from gold_eastwest import *
pd.set_option("display.width",220); rng=np.random.default_rng(7)
P930=pd.Series(p930,index=D); P1540=pd.Series(p1540,index=D)
ff=pd.read_csv(os.path.join(os.path.dirname(__file__),"..","data/macro/fred_DFF.csv")); ff.columns=["d","r"]
ff=pd.to_numeric(ff.r,errors="coerce").set_axis(pd.to_datetime(ff.d)).reindex(pd.date_range("2014-12-01","2026-12-31")).ffill().shift(2).reindex(D)/100
gap=pd.Series(D,index=D).shift(-1).sub(pd.Series(D,index=D)).dt.days.fillna(1)
r=cl.pct_change(); vol=r.ewm(span=30).std().shift(1)*np.sqrt(252); lev=(.15/vol).clip(upper=2)
sg=np.sign(cl-cl.shift(60)).shift(1)
def N(cost,signal=None,h1=None,h2=None,L=lev):
    a=P930 if h1 is None else pd.Series(at(E(*h1)),index=D); b=P1540 if h2 is None else pd.Series(at(E(*h2)),index=D)
    s=((b-a)>0) if signal is None else signal
    nx=a.shift(-1); x=(nx-b-cost)/b - ff*(gap-0.26)/360     # hold ~18h + weekend days, pay carry
    return (x.where(s)*L)   # booked on entry day
def T(cost,L=lev):
    pos=(sg*L).fillna(0); g=gap.shift(1).fillna(1)
    return pos*r-pos.diff().abs().fillna(0)*(cost/2)/cl-pos*ff*g/360-pos.abs()*(6*cost/252)/cl
def st(s,nm):
    s=s.reindex(D).fillna(0); s=s[s.index>="2015-04-15"]; e=(1+s).cumprod(); y=(1+s).groupby(s.index.year).prod()-1
    sh=lambda z: z.mean()/z.std()*np.sqrt(252)
    print(f"{nm:26s} yearly {(e.iloc[-1]**(252/len(s))-1)*100:5.1f}% Sharpe {sh(s):.2f} (15-22 {sh(s[:'2022']):.2f}, 23-26 {sh(s['2023':]):.2f}) worst drop {(e/e.cummax()-1).min()*100:.0f}% up yrs {(y>0).sum()}/{len(y)} | "+" ".join(f"{k%100}:{v*100:+.0f}" for k,v in y.items()))
    return s
for cost in (.35,1.0):
    print("\nROUND TRIP COST",cost,"+ carry + rolls")
    n=st(N(cost),"N overnight after US up"); st(N(cost,L=1.0),"N at fixed 1x"); t=st(T(cost),"T trend sized"); c=st(n+t,"COMBO N+T")
    st(lev*(r-ff*gap.shift(1)/360),"buy and hold sized")
print("corr N,T",round(n.corr(t),2))
# is the US-up signal doing anything? shuffle which days are traded
real=N(.35).fillna(0).mean(); s=(P1540-P930)>0
allon=N(.35,signal=pd.Series(True,index=D)); v=allon.dropna().values; k=int((s&allon.notna()).sum())
sh=np.array([rng.choice(v,k,replace=False).sum()/len(D) for _ in range(5000)]); print("random nights as good as the signal: %.1f%%"%((sh>=real).mean()*100))
print("Nudged times, net Sharpe-like t of N (cost .35, carry):")
for h1 in ((8,30),(9,0),(9,30),(10,0)):
    print("",h1,[f"{h2} {(lambda z:z.mean()/z.std()*np.sqrt(len(z)))(N(.35,h1=h1,h2=h2).dropna()):.1f}" for h2 in ((14,40),(15,10),(15,40),(16,10))])
# block bootstrap on the combo at cost 1.0
x=c.values; B=20; L=252; res=[]
for _ in range(5000):
    i=rng.integers(0,len(x)-B,L//B+1); z=np.concatenate([x[j:j+B] for j in i])[:L]; e=np.cumprod(1+z); res.append((e[-1]-1,(e/np.maximum.accumulate(np.r_[1,e])[1:]-1).min()))
res=np.array(res); print("Next-year simulation on $10k: median $%.0f, chance of losing year %.0f%%, bad-luck (1 in 20) $%.0f, chance of 25%%+ drop %.0f%%"%(np.median(res[:,0])*1e4,(res[:,0]<0).mean()*100,np.quantile(res[:,0],.05)*1e4,(res[:,1]<-.25).mean()*100))
print("sizing now: lev %.2f trend %+d; last close %.0f"%(lev.iloc[-1],sg.iloc[-1],cl.iloc[-1]), "1OZ per $10k:",round(lev.iloc[-1]*1e4/cl.iloc[-1],1))
pd.DataFrame(dict(N=n,T=t,combo=c)).to_csv(os.path.join(os.path.dirname(__file__),"..","reports","gold_combo_daily.csv"))
