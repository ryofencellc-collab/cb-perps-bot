import sys, os, glob
sys.path.insert(0, os.path.dirname(__file__))
from two_shifts import *
def mk(G,k,cost): 
    d,op,F,NX,vw=G; cl=F[:,-1]; pc=np.r_[np.nan,cl[:-1]]; sd=pd.Series(cl).pct_change().rolling(14).std().shift(1).values; mv=F[:,329]/pc-1; late=F[:,386]/NX[:,329]-1; gap=np.r_[(d[1:]-d[:-1]).days,99]; nx=np.r_[NX[1:,1]/F[:-1,388]-1,np.nan]; ok=(np.abs(mv)>=k*sd)&(late!=0)&(gap<=5)&(np.abs(nx)<.4)&(np.abs(mv)<.4); return pd.Series(np.where(ok,-np.sign(late)*nx-2*cost,np.nan),index=d)
def coin(s):
    x=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/c5m/{s}-USD_5m_*.csv.gz"))]); c0=x.columns[0]; t=pd.to_datetime(x[c0],utc=True,unit="s" if np.issubdtype(x[c0].dtype,np.number) else None); q=pd.Series(x["close"].values,index=(t+pd.Timedelta(minutes=5)).dt.tz_convert("America/New_York").dt.tz_localize(None)); q=q[~q.index.duplicated()].sort_index(); g=lambda h,m:(lambda z:z.set_axis(z.index.normalize()))(q[(q.index.hour==h)&(q.index.minute==m)]); return pd.DataFrame(dict(p4=g(16,0),p3=g(15,0),p355=g(15,55),p930=g(9,30)))
def cs(D,k,cost): r=D.p4.pct_change(); sd=r.rolling(14).std().shift(1); mv=D.p3/D.p4.shift(1)-1; late=D.p355/D.p3-1; nx=D.p930.shift(-1)/D.p355-1; return (-np.sign(late)*nx-2*cost).where((mv.abs()>=k*sd)&(late!=0))
tt=lambda z:z.mean()/z.std()*np.sqrt(len(z)) if len(z)>9 else np.nan
if __name__=="__main__":
    M={"Nasdaq":"usatechidxusd","S&P":"usa500idxusd","XLK":"xlkususd","SMH":"smhususd","IWM":"iwmususd","GDX":None,"GDXJ":None,"Oil":"lightcmdusd","Silver":"xagusd"}; G={k:grid(v) for k,v in M.items() if v and glob.glob(f"{R}/mkt/{v}_m1_2025*")}; G.update({k:grid(v,f"{R}/gx") for k,v in (("GDX","gdxususd"),("GDXJ","gdxjususd"))}); K={s:coin(s) for s in ("BTC","ETH")}
    for k in (2.,1.5,1.):
        P=pd.DataFrame({**{n:mk(g,k,2e-4) for n,g in G.items()},**{s:cs(D,k,6e-4) for s,D in K.items()}}); a=P.mean(axis=1).dropna(); z=a["2023":]; print(f"F1 swing {k}x: since 23 {z.mean()*1e4:+.1f}bp t {tt(z):+.1f} nights {len(z)} | before {a[:'2022'].mean()*1e4:+.1f}bp t {tt(a[:'2022']):+.1f} | by year",{y:round(v*1e4) for y,v in a.groupby(a.index.year).mean().items()}); 
        print("     each since 23 (bp,t,n):",{c:(round(P[c]["2023":].mean()*1e4),round(tt(P[c]["2023":].dropna()),1),int(P[c]["2023":].count())) for c in P if P[c]["2023":].count()>9})
    g=grid("qqqususd"); d,op,F,NX,vw=g; P=parts("qqqususd"); cl=F[:,-1]; pc=np.r_[np.nan,cl[:-1]]; sd=pd.Series(cl).pct_change().rolling(14).std().shift(1).values; mv=F[:,329]/pc-1; late=F[:,386]/NX[:,329]-1; sh=lambda s:s.mean()/s.std()*np.sqrt(252)
    nb=pd.Series(P.night.reindex(d).values,index=d); big=np.r_[False,(np.abs(mv)>=sd)[:-1]]; rose=np.r_[False,(late>0)[:-1]]; print("night return after big day: late rise %+.1fbp (n%d) late fall %+.1fbp (n%d); other nights %+.1fbp"%(nb[big&rose].mean()*1e4,(big&rose).sum(),nb[big&~rose].mean()*1e4,(big&~rose).sum(),nb[~big].mean()*1e4))
    f=nb.where(~(big&rose),0.); T0=((1+P.day)*(1+P.night)-1)["2017-03":]; T1=((1+P.day)*(1+f.reindex(P.index))-1)["2017-03":]; money("Two Shifts",T0); money("F2 filtered",T1); print("  per risk 17-19/20-22/23-24/25-26:",[(round(float(sh(T0[a:b])),2),round(float(sh(T1[a:b])),2)) for a,b in (("2017","2019"),("2020","2022"),("2023","2024"),("2025","2026"))])
