"""L2-L6 of reports/dayclock_prereg.md"""
import sys, os, glob
sys.path.insert(0,os.path.dirname(__file__))
from noise_area import grid, R
import numpy as np, pandas as pd
tt=lambda x:x.mean()/x.std()*len(x)**.5 if len(x)>5 else np.nan
def line(n,x): x=x.dropna(); return f"{n:34s} n {len(x):5d} avg {x.mean()*1e4:+6.1f} bp t {tt(x):+.1f} up {(x>0).mean():.0%}"
def crypto(s):
    x=pd.concat([pd.read_csv(f,usecols=["time","open"]) for f in sorted(glob.glob(f"{R}/c5m/{s}-USD_5m_*.csv.gz"))]).drop_duplicates("time").sort_values("time"); return pd.Series(x.open.values,index=pd.to_datetime(x.time,unit="s",utc=True).dt.tz_convert("America/New_York"))
def at(p,days,h,m=0,add=0):
    t=pd.DatetimeIndex([pd.Timestamp(d.year,d.month,d.day)+pd.Timedelta(days=add) for d in days]).tz_localize("America/New_York")+pd.Timedelta(hours=h,minutes=m); i=p.index.searchsorted(t); i=np.minimum(i,len(p)-1); ok=(p.index[i]-t)<pd.Timedelta(minutes=11); return np.where(ok,p.values[i],np.nan)
def L2():
    Q=grid("qqqususd")[0]; print("L2 BITCOIN FIXING HOUR"); X={}
    for s in ("BTC","ETH"):
        p=crypto(s); a,b=at(p,Q,15),at(p,Q,16,5); b0=at(p,Q,16); mv=pd.Series(b0/a-1,index=Q); z=mv/mv.rolling(20).std().shift(1); nx=np.r_[(Q[1:]-Q[:-1]).days,1]; E={"17:00":at(p,Q,17),"18:00":at(p,Q,18),"20:00":at(p,Q,20),"24:00":at(p,Q,0,0,1),"09:30":np.array(at(p,Q+pd.to_timedelta(nx,unit="D"),9,30))}
        for e,v in E.items():
            for th in (0,.5,1.): X[s,e,th]=(-np.sign(mv)*(v/b-1)-1e-3).where(z.abs()>=th)
    f={k:tt(X["BTC",*k]["2024-01-11":"2024"].dropna()) for k in [(e,t) for e in ("17:00","18:00","20:00","24:00","09:30") for t in (0,.5,1.)]}; print("  2024 t by version",{k:round(v,1) for k,v in f.items()}); k=max(f,key=f.get); print("  picked",k)
    for s in ("BTC","ETH"):
        for l,a,b in (("2018-23 control","2018","2024-01-10"),("2024","2024-01-11","2024"),("2025","2025","2025"),("2026","2026","2026")): print("  ",line(f"{s} {l}",X[(s,)+k][a:b]))
    p=crypto("BTC"); d=pd.Series(at(p,Q,15)/at(p,Q,9,30)-1,index=Q); r=pd.Series(at(p,Q,16)/at(p,Q,15,5)-1,index=Q); print("  ride the day's move 15:05-16:00 (before cost):",[line(y,(np.sign(d)*r)[y])[34:] for y in("2024","2025","2026")])
def L3():
    P="xom/cvx jpm/bac jpm/c bac/c ko/pep amat/lrcx oxy/dvn gdx/gdxj qqq/xlk dia/spx amd/nvda".split(); G={}; print("\nL3 TWINS")
    def g(s):
        if s not in G: G[s]=grid("usa500idxusd") if s=="spx" else grid(s+"ususd",f"{R}/gx" if s in("gdx","gdxj") else None)
        return G[s]
    X={}
    for pr in P:
        try: a,b=map(g,pr.split("/"))
        except FileNotFoundError: print('  no data',pr); continue
        ix=a[0].intersection(b[0]); ia,ib=a[0].get_indexer(ix),b[0].get_indexer(ix); da,db=np.log(a[2][ia]/a[1][ia][:,None]),np.log(b[2][ib]/b[1][ib][:,None]); na,nb_=np.log(a[3][ia]/a[1][ia][:,None]),np.log(b[3][ib]/b[1][ib][:,None])
        for h in (11,12,13,14):
            m=(h*60-570)-1; e=da[:,m]-db[:,m]; sd=pd.Series(e).rolling(60).std().shift(1).values; out=(da[:,387]-na[:,m+1])-(db[:,387]-nb_[:,m+1])
            for th in (1.5,2,3): X.setdefault((h,th),{})[pr]=pd.Series(np.where(np.abs(e/sd)>=th,-np.sign(e)*out/2-4e-4,np.nan),index=ix)
    D={k:pd.DataFrame(v) for k,v in X.items()}; day=lambda k,a,b:D[k][a:b].mean(axis=1).dropna(); f={k:tt(day(k,"2021","2023")) for k in D}; print("  2021-23 t",{k:round(v,1) for k,v in f.items()}); k=max(f,key=f.get); print("  picked",k,line("2024-26",day(k,"2024","2026"))); print("  before cost best 2024-26 t",round(max(tt(day(j,"2024","2026")+4e-4) for j in D),1))
def L4():
    d,op,F,NX,vw=grid("lightcmdusd"); w=d.weekday==2; print("\nL4 OIL REPORT"); a=F[:,58]; b=F[:,64]; en=NX[:,65]; s=np.sign(b/a-1); X={}
    for lab,q in (("ride",1),("fade",-1)):
        for h,m in ((11,30),(13,0),(14,30)): X[lab,h]=pd.Series(np.where(w,q*s*(F[:,h*60+m-571]/en-1)-3e-4,np.nan),index=d)
    f={k:tt(v[:"2020"].dropna()) for k,v in X.items()}; k=max(f,key=f.get); print("  2015-20 t",{j:round(v,1) for j,v in f.items()},"picked",k); print("  ",line("2021-26",X[k]["2021":])); print("  ",line("2026",X[k]["2026":]))
def L6():
    q=pd.read_csv(f"{R}/cd/auctions.csv.gz",parse_dates=["auction_date"]); q=q[q.inflation_index_security.fillna("No")!="Yes"]; y=q.original_security_term.fillna(q.security_term).astype(str).str.extract(r"(\d+)-Y")[0].astype(float); A=pd.DatetimeIndex(q[y.isin([10,20,30])].auction_date.unique()); d,op,F,NX,vw=grid("tltususd"); on=d.isin(A); print("\nL6 AUCTION DAYS",on.sum()); s=pd.Series(-(F[:,208]/NX[:,4]-1)-2e-4,index=d); l=pd.Series(F[:,387]/NX[:,212]-1-2e-4,index=d); 
    for n,x in (("short before",s),("long after",l),("both",s+l)):
        print("  ",line(n,x[on])," | other days",line("",x[~on])[34:]," |"," ".join(f"{a}-{b[2:]} {x[on][a:b].mean()*1e4:+.1f}bp" for a,b in(("2017","2020"),("2021","2023"),("2024","2026"))))
def L5():
    from cef_lazy import A,Y0,F4,LQ,N,K,ix,sp; print("\nL5 FUND EXTREMES"); B=np.zeros((N,4,K)); B3=np.zeros((N,3,K)); last=None
    for i in range(251,N):
        if i%5==0 or last is None: X=np.c_[np.ones(250),F4[i-250:i]]; Y=Y0[i-250:i]; last=(np.linalg.lstsq(X,Y,rcond=None)[0][1:],np.linalg.lstsq(X[:,:4],Y,rcond=None)[0][1:])
        B[i],B3[i]=last
    res=Y0-np.einsum("ij,ijk->ik",F4,B); s5=pd.DataFrame(res).rolling(5).sum(); z=(s5/s5.rolling(250).std().shift(5)).values; sh=lambda x:x.mean()/x.std()*252**.5
    def bk(th,h,c=.0015):
        P=np.zeros((N,K)); left=np.zeros(K,int)
        for i in range(300,N-2):
            left=np.maximum(left-1,0); P[i+2]=0; new=(z[i]<=-th)&LQ[i]; left[new]=h; P[i+2]=left>0
        P*=np.minimum(.1,1/np.maximum(P.sum(1),1))[:,None]; H=np.einsum("ik,ijk->ij",P,np.roll(B3,2,0)); return pd.Series((P*Y0).sum(1)-(H*sp.values).sum(1)-np.abs(np.diff(P,axis=0,prepend=0)).sum(1)*c-np.abs(np.diff(H,axis=0,prepend=0)).sum(1)*2e-4,index=ix),P
    f={(t,h):sh(bk(t,h)[0]["2008-07":"2016"]) for t in (2,3,4) for h in (5,10,20)}; k=max(f,key=f.get); print("  2008-16 per risk",{j:round(v,2) for j,v in f.items()},"picked",k); two=pd.read_pickle("/tmp/two.pkl"); two=two if isinstance(two,pd.Series) else two.iloc[:,0]
    for c in (.0005,.0015,.0025):
        x,P=bk(*k,c); y=x["2017":]; e=(1+y).cumprod(); print(f"  cost {c*1e4:.0f}bp 17-19 {sh(x['2017':'2019']):+.2f} 20-22 {sh(x['2020':'2022']):+.2f} 23-26 {sh(x['2023':]):+.2f} | ROI {(e.iloc[-1]**(252/len(y))-1)*100:.1f}% t {tt(y):.1f} drop {(e/e.cummax()-1).min()*100:.0f}% 2026 {((1+x['2026':]).prod()-1)*100:+.1f}% link {y.corr(two):+.2f} money used {P[-2500:].sum(1).mean():.0%}")
if __name__=="__main__":
    for f in ([globals()[a] for a in sys.argv[1:]] or (L2,L3,L4,L6,L5)):
        try: f()
        except Exception as e: import traceback; traceback.print_exc()
