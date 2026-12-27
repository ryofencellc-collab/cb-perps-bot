import sys, os, itertools
sys.path.insert(0, os.path.dirname(__file__))
from noise_area import *
OLD="tsla nvda amd aapl amzn msft nflx pltr googl mu avgo intc baba".split(); C=3e-4
def load(T): return {t:grid(t+"ususd") for t in T if os.path.exists(f"{R}/mkt/{t}ususd_m1_2024.csv.gz")}
AT={"09:35":4,"10:00":29,"11:00":89,"12:00":149,"13:00":209,"14:00":269}
def leg(G,at,ref,thx,ex):
    d,op,F,NX,vw=G; pc=np.r_[np.nan,F[:-1,-1]]; b=pc if ref=="prior close" else op; m=F[:,at]/b-1; e=NX[:,at]; gap=np.r_[(d[1:]-d[:-1]).days,99]
    x=F[:,min(at+60,389)] if ex=="1h" else F[:,329] if ex=="15:00" else F[:,388] if ex=="15:59" else np.where(gap<=5,np.r_[NX[1:,1],np.nan],np.nan); r=x/e-1; ok=(np.abs(m)>=thx)&(np.abs(m)<.4)&(np.abs(r)<.4); return pd.Series(np.where(ok,np.sign(m)*r,np.nan),index=d)
def day(GG,*k): return pd.DataFrame({t:leg(G,*k) for t,G in GG.items()}).mean(axis=1).dropna()
tt=lambda z:z.mean()/z.std()*np.sqrt(len(z)) if len(z)>15 else np.nan
if __name__=="__main__":
    A=load(OLD); B=load(open("/tmp/fresh24.txt").read().split()); print("stocks",len(A),len(B)); rows=[]
    for at,ref,thx,ex in itertools.product(AT,("prior close","open"),(.03,.05,.08),("1h","15:00","15:59","next 09:32")):
        if ref=="open" and at=="09:35" and thx>.05: continue
        a=day(A,AT[at],ref,thx,ex)
        for sg,nm in ((1,"ride"),(-1,"fade")): z=sg*a-2*C; rows.append((nm,at,ref,thx,ex,len(z["2023":"2024"]),z["2023":"2024"].mean()*1e4,tt(z["2023":"2024"]),z["2025":].mean()*1e4,tt(z["2025":]),z[:"2022"].mean()*1e4))
    T=pd.DataFrame(rows,columns="side at ref move exit n2324 bp2324 t2324 bp2526 t2526 before23".split()); print(len(T),"versions; past step 1:"); P=T[(T.t2324>2.5)&(T.n2324>=80)].copy()
    P["fresh_bp"]=np.nan;P["fresh_t"]=np.nan
    for i,x in P.iterrows(): z=(1 if x.side=="ride" else -1)*day(B,AT[x["at"]],x.ref,x["move"],x.exit)["2023":]-2*C; P.loc[i,["fresh_bp","fresh_t"]]=[z.mean()*1e4,tt(z)]
    print(P.round(1).to_string()); T["score"]=T.t2324; print("\nstrongest on the old stocks over all of 2023-26 (information only):"); T["tall"]=(T.t2324+T.t2526)/np.sqrt(2); print(T.sort_values("tall",ascending=False).head(8).round(1).to_string()); T.to_csv(f"{R}/reports/movers_search.csv",index=False)
