"""F, I, L, C of reports/newinfo_prereg.md"""
import sys, os, glob
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, numba as nb
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); rd=lambda f:pd.read_csv(f"{R}/{f}",index_col=0,parse_dates=True)
sh=lambda z:z.mean()/z.std()*252**.5 if len(z)>5 and z.std()>0 else np.nan; tt=lambda z:z.mean()/z.std()*len(z)**.5 if len(z)>5 and z.std()>0 else np.nan
def al(y,m): X=np.c_[np.ones(len(m)),m]; b,*_=np.linalg.lstsq(X,y,rcond=None); e=y-X@b; return b[0]/((e@e)/(len(y)-2)*np.linalg.inv(X.T@X)[0,0])**.5
def stocks():
    SA=rd("sd/close.csv.gz"); r=SA.pct_change(fill_method=None); r=r.where(r.abs()<.5); M=pd.read_csv(f"{R}/sd/members.csv.gz",parse_dates=["date"]); IN=pd.DataFrame(False,index=SA.index,columns=SA.columns); md=M.date.tolist()
    for i,(d,t) in enumerate(zip(M.date,M.tickers)): e=md[i+1] if i+1<len(md) else pd.Timestamp("2100"); IN.loc[(IN.index>=d)&(IN.index<e),[c for c in t.split(",") if c in IN]]=True
    return SA,r,IN
def F():
    SA,r,IN=stocks(); S=rd("ni/shortshare.csv.gz").reindex(index=SA.index,columns=SA.columns).where(IN); print("F SHORT SELLERS days",S.notna().any(axis=1).sum(),"average short share",round(S.stack().mean(),2)); rel=S-S.rolling(60,min_periods=40).mean(); sd=S.rolling(60,min_periods=40).std(); X={}
    for w in (1,5,20):
        z=(rel.rolling(w,min_periods=max(1,w-1)).mean()/sd*w**.5); k=z.rank(axis=1,pct=True); raw=(k>.8)*1.-(k<.2)*1.
        for h in (1,5):
            p=raw.rolling(h).mean(); p=p.div(p.abs().sum(axis=1).replace(0,np.nan)/2,axis=0).fillna(0); q=p.shift(2); X[w,h]=((q*r).sum(axis=1),q.diff().abs().sum(axis=1)*5e-4+.01/252)
    f={k+(s,):tt((s*g-c)["2018-11":"2021"]) for k,(g,c) in X.items() for s in (1,-1)}; k=max(f,key=f.get); g,c=X[k[:2]]; x=k[2]*g-c; print("  pick t",{a:round(b,1) for a,b in f.items()},"picked (window, hold, +1 = buy the heavily shorted)",k)
    print("  judge:"," | ".join(f"{a}-{b} {((1+x[a:b]).prod()-1)*100:+.1f}% t {tt(x[a:b]):+.1f}" for a,b in (("2022","2023"),("2024","2025"),("2026","2026"),("2022","2026")))); print("  before cost, judge t for all:",{k_:round(tt(g_["2022":]),1) for k_,(g_,_) in X.items()})
def I():
    SA,r,IN=stocks(); x=pd.read_csv(f"{R}/ni/insiders.csv.gz",dtype=str); x["f"]=pd.to_datetime(x.FILING_DATE,format="mixed"); x["usd"]=pd.to_numeric(x.TRANS_SHARES,errors="coerce")*pd.to_numeric(x.TRANS_PRICEPERSHARE,errors="coerce"); b=x[(x.TRANS_CODE=="P")&x.RPTOWNER_RELATIONSHIP.fillna("").str.contains("Officer|Director")&x.usd.between(1e3,2e8)].sort_values("f"); print("\nI INSIDERS buys",len(b),"stocks",b.t.nunique()); ev=[]
    for t,g in b.groupby("t"):
        if t not in SA: continue
        last=None
        for d in g.f.unique():
            w=g[(g.f<=d)&(g.f>d-pd.Timedelta(days=30))]
            if w.RPTOWNERCIK.nunique()>=2 and w.usd.sum()>=2e5 and (last is None or (d-last).days>30): ev.append((d,t)); last=d
    spy=rd("cd/cty_adj.csv.gz").SPY.pct_change().reindex(SA.index).fillna(0); inn=IN.values; print("  events",len(ev))
    for h in (20,60):
        P=np.zeros(SA.shape); z=[]
        for d,t in ev:
            i=SA.index.searchsorted(pd.Timestamp(d),side="right"); j=SA.columns.get_loc(t)     # first close after the filing day
            if i+1>=len(SA) or not inn[i,j]: continue
            P[i+1:i+1+h,j]=1; q=r.values[i+1:i+1+h,j]-spy.values[i+1:i+1+h]; z.append((SA.index[i],np.nansum(q)-1.2e-3))
        w=P*np.minimum(.1,1/np.maximum(P.sum(1),1))[:,None]; y=pd.Series((w*np.nan_to_num(r.values)).sum(1)-w.sum(1)*spy.values-np.abs(np.diff(w,axis=0,prepend=0)).sum(1)*6e-4,index=SA.index)["2015":]; Z=pd.Series([v for _,v in z],index=[a for a,_ in z]).sort_index(); print(f"  hold {h}: events used {len(Z)} avg {Z.mean()*100:+.2f}% median {Z.median()*100:+.2f}% beat SPY {(Z>0).mean():.0%} | book t {tt(y):+.1f} ROI {((1+y).prod()**(252/len(y))-1)*100:+.1f}% | "+" ".join(f"{a}-{b[2:]} t {tt(y[a:b]):+.1f}" for a,b in (("2015","2018"),("2019","2022"),("2023","2026")))+f" 2026 {((1+y['2026':]).prod()-1)*100:+.1f}% money used {w.sum(1).mean():.0%}")
def L():
    print("\nL FORCED SELLERS IN CRYPTO"); C="BTC ETH SOL XRP DOGE".split(); G={}; day={}
    for s in C:
        m=pd.read_parquet(f"{R}/ni/oi_{s}.parquet"); t0=int(m.t.min()//5*5); n=int((m.t.max()-t0)//5)+1; ix=((m.t-t0)//5).values; oi=np.full(n,np.nan); cr=oi.copy(); oi[ix]=m.oi.values; cr[ix]=m.crowd.values; oi=pd.Series(np.where(oi>0,oi,np.nan)).ffill(limit=6); x=pd.concat([pd.read_parquet(f,columns=["t","c"]) for f in sorted(glob.glob(f"{R}/fd/perp_{s}_*.parquet"))]); c=pd.Series(x.c.values,index=x.t.values); c=c[~c.index.duplicated()]; p=np.log(c.reindex(t0+np.arange(n)*5+4).ffill(limit=3).values)   # price at the end of each 5-minute bar
        # the open-interest stamp marks the bar start; use it one bar later
        lo=np.log(oi.shift(1)); d=(lo-lo.shift(12)).values; r1=np.r_[np.full(12,np.nan),p[12:]-p[:-12]]; sd=pd.Series(r1).rolling(8640,min_periods=4000).std().shift(1).values; G[s]=(p,d,r1/sd,t0,n); day[s]=(cr,t0,n)
        G[s]+=tuple(pd.Series(d).rolling(8640,min_periods=4000).quantile(q).shift(1).values for q in (.005,.001))
    X={}
    for iq in (0,1):
        for h in (12,48,288):
            o=[]
            for s in C:
                p,d,z,t0,n=G[s][:5]; q=G[s][5+iq]; ev=np.where((d<q)&(np.abs(z)>2))[0]; free=0
                for i in ev:
                    if i<free or i+1+h>=n: continue
                    g=-np.sign(z[i])*(p[i+1+h]-p[i+1]); free=i+1+h
                    if g==g: o.append((pd.Timestamp((t0+i*5)*60,unit="s"),s,np.exp(g)-1-8e-4,-np.sign(z[i])))
            X[(.995,.999)[iq],h//12]=pd.DataFrame(o,columns=["d","s","g","side"]).set_index("d").sort_index()
    ds=lambda x:x.g.groupby(x.index.normalize()).mean(); f={k:tt(ds(v["2022":"2023"])) for k,v in X.items()}; k=max(f,key=f.get); print("  2022-23 t",{a:round(b,1) for a,b in f.items()},"picked",k)
    for kk in X: v=X[kk]; print(f"   {kk}: "+" | ".join(f"{y} n {len(v.loc[y])} {v.loc[y].g.mean()*1e4:+.0f} bp t {tt(ds(v.loc[y])):+.1f}" for y in ("2022","2023","2024","2025","2026"))+(" <- picked" if kk==k else ""))
    v=X[k]["2024":]; print("  judge 2024-26 t %.1f, buys %+.0f sells %+.0f bp, by coin %s"%(tt(ds(v)),v[v.side>0].g.mean()*1e4,v[v.side<0].g.mean()*1e4,{s:round(v[v.s==s].g.mean()*1e4) for s in C})); X[k].to_pickle("/tmp/liq.pkl")
    P={};Q={}
    for s in C: cr,t0,n=day[s]; i=pd.to_datetime((t0+np.arange(n)*5)*60,unit="s"); P[s]=pd.Series(G[s][0],index=i).resample("D").last(); Q[s]=pd.Series(cr,index=i).ffill(limit=12).resample("D").last()
    P,Q=pd.DataFrame(P),np.log(pd.DataFrame(Q)); rr=np.exp(P.diff())-1; z=((Q-Q.rolling(30).mean())/Q.rolling(30).std()).clip(-2,2)/2; vol=rr.rolling(30).std()*365**.5; Y={}
    for h in (1,3,7): w=(-z*(.3/vol)).rolling(h).mean()/5; w=w.div(np.maximum(w.abs().sum(axis=1),1),axis=0).shift(1); Y[h]=(w*rr).sum(axis=1)-w.diff().abs().sum(axis=1)*4e-4
    f={h:tt(y["2022":"2023"]) for h,y in Y.items()}; h=max(f,key=f.get); print("L2 crowd fade 2022-23 t",{a:round(b,1) for a,b in f.items()},"picked",h," | ".join(f"{y} {((1+Y[h][y]).prod()-1)*100:+.0f}% t {tt(Y[h][y]):+.1f}" for y in ("2024","2025","2026")),"| 24-26 t %.1f"%tt(Y[h]["2024":]))
def C():
    x=pd.read_csv(f"{R}/ni/cot.csv.gz",parse_dates=["d"]); x["name"]=x.name.str.upper(); MK={"SPY":"^E-MINI S&P 500 (STOCK INDEX|- CHI)","QQQ":"NASDAQ-100 (STOCK INDEX \\(MINI\\)|MINI)|^NASDAQ MINI","IWM":"RUSSELL 2000 MINI|RUSSELL E-MINI|E-MINI RUSSELL 2000","TLT":"^U.S. TREASURY BONDS -|^UST BOND","IEF":"^10-YEAR U.S. TREASURY NOTES|^UST 10Y NOTE","GLD":"^GOLD - COMM","SLV":"^SILVER - COMM","CPER":"^COPPER-|^COPPER- #1","PPLT":"^PLATINUM - ","USO":"^CRUDE OIL, LIGHT SWEET - NEW|^WTI-PHYSICAL","UNG":"^NATURAL GAS - NEW|^NAT GAS NYME","CORN":"^CORN - CHI","WEAT":"^WHEAT - CHI|^WHEAT-SRW","SOYB":"^SOYBEANS - CHI","CANE":"^SUGAR NO. 11","FXE":"^EURO FX - CHI","FXY":"^JAPANESE YEN - CHI","FXB":"^BRITISH POUND","FXA":"^AUSTRALIAN DOLLAR","FXC":"^CANADIAN DOLLAR"}; W=rd("wd/wide.csv.gz"); Z={}
    for f,pat in MK.items():
        g=x[x.name.str.contains(pat,regex=True)]; g=g.sort_values("oi").drop_duplicates("d",keep="last").set_index("d").sort_index()
        if len(g)<300: print("  few rows",f,len(g)); continue
        Z[f]=(pd.to_numeric(g.cl,errors="coerce")-pd.to_numeric(g.cs,errors="coerce"))/pd.to_numeric(g.oi,errors="coerce")
    Z=pd.DataFrame(Z); Z=Z.groupby(Z.index).last(); k=Z.rolling(156,min_periods=100).rank(pct=True); s=(k>.8)*1.-(k<.2)*1.; s.index=s.index+pd.Timedelta(days=6)   # Tuesday data, trade the Monday close
    P=W[list(Z)]; r=P.pct_change(fill_method=None).where(P.notna()); r=r.where(r.abs()<.4); vol=r.rolling(60).std()*252**.5; w=s.reindex(r.index.union(s.index)).ffill(limit=8).reindex(r.index).fillna(0)*(.1/vol)/len(Z.columns)*3; w=w.shift(1).fillna(0); hold=((.1/vol)/len(Z.columns)*3).shift(1).fillna(0); m=(hold*r).sum(axis=1); g=(w*r).sum(axis=1); c=w.diff().abs().sum(axis=1)*3e-4; print("\nC FUTURES POSITIONS markets",Z.shape[1]); f={q:tt((q*g-c)["2009":"2016"]) for q in (1,-1)}; q=max(f,key=f.get); y=q*g-c; print("  pick t",{a:round(b,1) for a,b in f.items()},"picked",q,"| judge alpha t %.1f"%al(y["2017":].values,m["2017":].values),"per risk %.2f"%sh(y["2017":]),"| "+" ".join(f"{a}-{b[2:]} {sh(y[a:b]):+.2f}" for a,b in (("2017","2019"),("2020","2022"),("2023","2026"),("2026","2026"))))
if __name__=="__main__":
    import traceback
    for a in sys.argv[1:]:
        try: globals()[a]()
        except Exception: traceback.print_exc()
