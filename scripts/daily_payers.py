import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from noise_area import *
def lev(cl,cap=2.): r=np.r_[np.nan,cl[1:]/cl[:-1]-1]; return np.minimum(cap,.02/pd.Series(r).rolling(14).std().shift(1).values)
@njit
def orb(op,F,HI,LO,NX,pc,cost,lv):
    n=len(op); o=np.full(n,np.nan)
    for i in range(1,n):
        if not lv[i]==lv[i]: continue
        d=np.sign(F[i,4]-op[i]); o[i]=0.
        if d==0: continue
        e=NX[i,4]; s=np.nanmin(LO[i,:5]) if d>0 else np.nanmax(HI[i,:5]); x=F[i,389]
        for t in range(5,390):
            if d>0 and LO[i,t]<=s: x=min(s,F[i,t]) if F[i,t]<s else s; break
            if d<0 and HI[i,t]>=s: x=max(s,F[i,t]) if F[i,t]>s else s; break
        o[i]=lv[i]*(d*(x/e-1)-2*cost)
    return o
@njit
def vwr(F,NX,vw,cost,lv,step):
    n=len(F); o=np.full(n,np.nan)
    for i in range(n):
        if not lv[i]==lv[i]: continue
        p=0.;last=0.;e=1.
        for t in range(4,385,step):
            w=lv[i] if F[i,t]>vw[i,t] else -lv[i]
            if w!=p:
                x=NX[i,t]
                if p!=0: e*=1+p*(x/last-1)
                e*=1-abs(w-p)*cost; p=w; last=x
        e*=(1+p*(F[i,389]/last-1))*(1-abs(p)*cost); o[i]=e-1
    return o
def books(inst,cost=.5e-4,dirn=None):
    G=grid(inst,dirn); days,op,F,NX,vw=G; m=gold.load_m1(data_dir=dirn or f"{R}/mkt",pattern=f"{inst}_m1_*.csv.gz"); et=pd.DatetimeIndex(m.et); mi=et.hour*60+et.minute-570; k=(mi>=0)&(mi<390); di=days.get_indexer(et[k].normalize()); z=di>=0
    HI=np.full(F.shape,np.nan); LO=HI.copy(); HI[di[z],mi[k][z]]=m.h.values[k][z]; LO[di[z],mi[k][z]]=m.l.values[k][z]
    cl=F[:,-1]; pc=np.r_[np.nan,cl[:-1]]; lv=lev(cl); gapd=np.r_[99,(days[1:]-days[:-1]).days]; B={}
    B["D1 noise area"]=run(G,cap=2.,cost=cost)[1][:,0]; B["D2 5-min opening range"]=orb(op,F,HI,LO,NX,pc,cost,lv)
    B["D3 last half hour"]=lv*(np.sign(F[:,29]/pc-1)*(cl/NX[:,359]-1)-2*cost); mv=F[:,359]/pc-1; B["D4 big-day chase"]=np.where(np.abs(mv)>=.01,lv*(np.sign(mv)*(cl/NX[:,359]-1)-2*cost),0.)
    B["D5 VWAP rider"]=vwr(F,NX,vw,cost,lv,5); on=NX[:,0]/pc-1; ok=gapd<=5; B["D6 overnight"]=np.where(ok,lv*(on-2*cost),0.); dn=np.r_[False,(cl[1:]<cl[:-1])][:len(cl)]; dn=np.r_[False,dn[:-1]]; B["D7 overnight after down day"]=np.where(ok&dn,lv*(on-2*cost),0.)
    g=op/pc-1; o=np.zeros(len(op))
    for i in np.where((np.abs(g)>=.003)&(np.abs(g)<=.015)&np.isfinite(lv))[0]:
        d=-np.sign(g[i]); e=NX[i,0]; h=np.where(d*(F[i,1:150]-pc[i])>=0)[0]; x=pc[i] if len(h) else F[i,149]; o[i]=lv[i]*(d*(x/e-1)-2*cost)
    B["D8 gap fade"]=o; return pd.DataFrame(B,index=days).dropna()
def show(D):
    rows=[]; sh=lambda z:z.mean()/z.std()*np.sqrt(252)
    for k in D: s=D[k]; e=(1+s).cumprod(); wk=(1+s).resample("W-FRI").prod()-1; y=lambda a,b:((1+s[a:b]).prod()**(252/max(1,len(s[a:b])))-1)*100; rows.append(dict(rule=k,ROI=y(None,None),drop=(e/e.cummax()-1).min()*100,risk=sh(s),r15_22=sh(s[:"2022"]),r23_25=sh(s["2023":"2025"]),r26=sh(s["2026":]),y2024=y("2024","2024"),y2025=y("2025","2025"),y2026=y("2026","2026"),weeks_up=(wk>0).mean()*100,avg_week_10k=wk.mean()*1e4,avg_week_2026=wk["2026"].mean()*1e4))
    return pd.DataFrame(rows).round(2)
if __name__=="__main__":
    pd.set_option("display.width",230); A={}
    for nm,i in (("Nasdaq","usatechidxusd"),("S&P","usa500idxusd")):
        for c in (.5,1.): D=books(i,c*1e-4); print(f"\n{nm}, {c} bp a side, max 2x"); print(show(D).to_string(index=False)); A[(nm,c)]=D
    pd.to_pickle(A,"/tmp/daily.pkl"); print("\nlinks (Nasdaq)"); print(A[("Nasdaq",.5)].corr().round(2).to_string())
