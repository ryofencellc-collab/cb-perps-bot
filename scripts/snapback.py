import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from two_shifts import *
OLD="tsla nvda amd aapl amzn msft nflx".split(); NEW="pltr googl mu avgo intc baba".split(); CTL="jnj pg ko pep mcd ups".split()
def snap(t,m0=329,thx=.05,cost=2e-4):
    d,op,F,NX,vw=grid(t+"ususd"); cl=F[:,-1]; pc=np.r_[np.nan,cl[:-1]]; mv=F[:,m0]/pc-1; ok=(np.abs(mv)>=thx)&(np.abs(mv)<.35); nx=np.r_[NX[1:,1]/cl[:-1]-1,np.nan]; nx=np.where((np.abs(nx)<.35)&(np.r_[(d[1:]-d[:-1]).days,99]<=5),nx,np.nan); late=cl/NX[:,m0]-1; return pd.Series(np.where(ok&(late!=0),-np.sign(late)*nx-2*cost,np.nan),index=d)
def port(T,**k): return pd.DataFrame({t:snap(t,**k) for t in T})
def rep(nm,D):
    x=D.stack().dropna(); q=D.mean(axis=1).fillna(0); a=D.mean(axis=1).dropna(); y=lambda s:s.groupby(s.index.get_level_values(0).year).mean().mul(1e4).round(0).to_dict(); z=a["2023":]; w=q["2023":]; e=(1+w).cumprod()
    print(f"{nm:34s} since 23: {z.mean()*1e4:+6.1f}bp a day-trade, t {z.mean()/z.std()*np.sqrt(len(z)):+.1f}, days {len(z)}, win {(z>0).mean()*100:.0f}% | before 23: {a[:'2022'].mean()*1e4:+.1f}bp | ROI {((1+w).prod()**(252/len(w))-1)*100:+.0f}%/yr drop {(e/e.cummax()-1).min()*100:.0f}% | by year bp {y(a)}")
if __name__=="__main__":
    for thx in (.05,.03):
        for m0,l in ((329,"15:00"),(359,"15:30")):
            for nm,T in (("used before",OLD),("FRESH heavy",NEW),("control",CTL)): rep(f"{nm} {l} {thx:.0%}",port(T,m0=m0,thx=thx))
    rep("FRESH heavy 15:00 5% stress",port(NEW,cost=6e-4)); print("each fresh stock since 23, bp and count:",{t:(round(s["2023":].mean()*1e4,1),int(s["2023":].count())) for t,s in port(NEW).items()})
