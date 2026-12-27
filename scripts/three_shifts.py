import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from more_shifts import *
g=pd.read_csv(f"{R}/data/GLD_1d.csv.gz",parse_dates=["date"]).set_index("date").close; W=target(g,cap=1.); GR=g.pct_change(); G=grid("qqqususd"); d,op,F,NX,vw=G; cl=F[:,-1]; pc=np.r_[np.nan,cl[:-1]]; gap=np.r_[99,(d[1:]-d[:-1]).days]; rf=FF.reindex(d,method="ffill").values
def three(dc,nc,tv,gs,cost=.5e-4,shift=0):
    dy=run(G,cap=dc,tv=tv,cost=cost,shift=shift)[1][:,0]; lv=np.minimum(nc,lev(cl,99)*tv/.02); lv=np.where(gap<=5,lv,0.); w=(W*gs).reindex(d).shift(1).fillna(0).values; lv=np.minimum(lv,2.-w); ng=lv*(NX[:,1]/pc-1-2*cost); gr=GR.reindex(d).fillna(0).values; gr=np.where(np.abs(gr)<.2,gr,0); dw=np.abs(np.diff(np.r_[0,w]))*2e-4
    fin=np.maximum(np.nan_to_num(lv)+w-1,0)*(rf+.015)*np.minimum(gap,5)/365; s=pd.DataFrame(dict(a=dy,b=ng,c=w*gr-dw-fin),index=d).dropna()["2017-03":]; return (1+s.a)*(1+s.b+s.c)-1
def odds(s,n=8000,seed=3):
    r=np.random.default_rng(seed); w=s.values; z=np.array([np.cumprod(1+np.concatenate([w[a:a+10] for a in r.integers(0,len(w)-10,26)])[:252]) for _ in range(n)]); e=z[:,-1]; dd=(z/np.maximum.accumulate(np.c_[np.ones(n),z],1)[:,1:]).min(1)-1; return f"one year on $10k: middle ${1e4*np.median(e):.0f}, 1-in-20 bad ${1e4*np.quantile(e,.05):.0f}, lose {np.mean(e<1)*100:.0f}%, chance of a 30%+ drop {np.mean(dd<-.3)*100:.0f}%"
if __name__=="__main__":
    sh=lambda z:z.mean()/z.std()*np.sqrt(252)
    for nm,a in (("base",(2,1,.02)),("bigger",(3,1.5,.03)),("max",(4,2,.04))):
        for cs,sf,lab in ((.5e-4,0,""),(1e-4,1," BAD FILLS")):
            two=three(*a,0.,cs,sf); th=three(*a,.5 if nm=="base" else .75 if nm=="bigger" else 1.,cs,sf); money(f"{nm}: two{lab}",two); money(f"{nm}: three{lab}",th); print("     per-risk 17-22/23-25/26: two",[round(sh(two[x:y]),2) for x,y in (("2017","2022"),("2023","2025"),("2026","2026"))],"three",[round(sh(th[x:y]),2) for x,y in (("2017","2022"),("2023","2025"),("2026","2026"))]); print("     ",odds(th["2024-05-10":]) if not lab else odds(th))
