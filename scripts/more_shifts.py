import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from two_shifts import *
f=pd.read_csv(f"{R}/data/macro/fred_DFF.csv").set_axis(["d","r"],axis=1); FF=(pd.to_numeric(f.r,errors="coerce").set_axis(pd.to_datetime(f.d))/100).ffill().shift(2)
FU="iwm dia smh xlk xle xlf tlt".split(); ST="tsla aapl amzn msft ba nvda amd nflx".split()
def split_fix(inst):
    """drop days around splits/bad ticks: overnight jumps over 35%"""
    P=parts(inst+"ususd",cost=1e-4); return P.where((P.night.abs()<.35)&(P.day.abs()<.35)).dropna()
if __name__=="__main__":
    have=[t for t in FU+ST if os.path.exists(f"{R}/mkt/{t}ususd_m1_2017.csv.gz") or os.path.exists(f"{R}/mkt/{t}ususd_m1_2018.csv.gz")]; print("have",have); D={t:split_fix(t) for t in have}; day=pd.DataFrame({t:D[t].day for t in have})["2017-03":]; nt=pd.DataFrame({t:D[t].night for t in have})["2017-03":]; Q=parts("qqqususd")["2017-03":]
    sh=lambda z:z.mean()/z.std()*np.sqrt(252); print("each market, per-risk day | night : 17-22 / 23-25 / 26"); [print(f"  {t:5s} "+" | ".join(" / ".join(f"{sh(x[t][a:b].dropna()):+.2f}" for a,b in (("2017","2022"),("2023","2025"),("2026","2026"))) for x in (day,nt))) for t in have]
    print("\nB. day-rule baskets (equal weight, each max 2x -> average, so total max 2x)"); BK={"funds":[t for t in FU if t in have],"stocks":[t for t in ST if t in have],"all":have}
    for k,v in BK.items(): money("day "+k,day[v].mean(axis=1).fillna(0)); 
    print("C. night baskets, max 1x total"); 
    for k,v in BK.items(): money("night "+k,nt[v].mean(axis=1).fillna(0))
    print("links with QQQ day / night:",{t:(round(day[t].corr(Q.day),2),round(nt[t].corr(Q.night),2)) for t in have})
    ix=Q.index; one=lambda d,n:(1+d.reindex(ix).fillna(0))*(1+n.reindex(ix).fillna(0))-1; print("\nCombinations"); money("TWO SHIFTS (frozen)",one(Q.day,Q.night))
    dst=day[BK["stocks"]].mean(axis=1); dal=day.mean(axis=1); money("half QQQ, half stock-basket day",one(.5*Q.day+.5*dst,Q.night)); money("both days full (up to 4x)",one(Q.day+dst,Q.night)); money("half QQQ half all, day",one(.5*Q.day+.5*dal,Q.night))
    print("\nD. more size (QQQ)"); G=grid("qqqususd"); d,op,F,NX,vw=G; cl=F[:,-1]; pc=np.r_[np.nan,cl[:-1]]; gap=np.r_[99,(d[1:]-d[:-1]).days]; rf=FF.reindex(d,method="ffill").values
    for dc,nc,tv in ((2,1,.02),(3,1,.02),(4,1,.02),(2,1.5,.02),(3,1.5,.03),(4,2,.03),(4,2,.04)):
        dy=run(G,cap=dc,tv=tv)[1][:,0]; lv=np.minimum(nc,lev(cl,99)*tv/.02); ng=np.where(gap<=5,lv*(NX[:,1]/pc-1-1e-4)-np.maximum(lv-1,0)*(rf+.015)*gap/365,0.); s=pd.DataFrame(dict(a=dy,b=ng),index=d).dropna()["2017-03":]; money(f"day {dc}x night {nc}x, target {tv:.0%}",(1+s.a)*(1+s.b)-1)
