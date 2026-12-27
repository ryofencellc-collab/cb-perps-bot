"""K1-K6 of reports/causes_prereg.md"""
import sys, os
sys.path.insert(0,os.path.dirname(__file__))
from causes_local import *
rd=lambda f:pd.read_csv(f"{R}/{f}",index_col=0,parse_dates=True)
tt=lambda x:x.mean()/x.std()*len(x)**.5
def events(A,U,H,mode,n,cost,anchor=12,usd=.3,off=4,hold=15,lo=2004,mem=None,sc=.03):
    """one trade a year around the end of month `anchor`. returns DataFrame year x (raw, hedged, short leg hedged)"""
    r=A.pct_change(fill_method=None); h=H.pct_change(fill_method=None).reindex(A.index).fillna(0); ix=A.index; out={}
    for y in range(lo,2027):
        me=ix[(ix.year==y)&(ix.month==anchor)]
        if len(me)<15: continue
        e=ix.get_loc(me[-off]); x=ix.get_loc(me[-1])+hold; s=e-250
        if x>=len(ix) or s<0: continue
        if anchor==12: s=ix.get_loc(ix[ix.year==y][0])-1; s=max(s,0)
        p=A.iloc[e]/A.iloc[s]-1; ok=(U.iloc[e-60:e].median()>usd)&(A.iloc[s:e+1].notna().mean()>.97)
        if mem is not None: ok&=pd.Series(A.columns.isin(mem(ix[e])),index=A.columns)
        p=p[ok].dropna()
        if len(p)<3*n: continue
        def leg(names):
            z=(A[names].iloc[x].fillna(A[names].iloc[e:x+1].ffill().iloc[-1])/A[names].iloc[e]-1).mean(); q=r[names].iloc[e-250:e].mean(axis=1); X=np.c_[np.ones(250),h.iloc[e-250:e].values]; b=np.linalg.lstsq(X,q.fillna(0).values,rcond=None)[0][1:]; return z,z-(b*(H.iloc[x]/H.iloc[e]-1).values).sum()-abs(b).sum()*2e-4,b
        L,S=leg(p.nsmallest(n).index),leg(p.nlargest(n).index); out[y]=dict(raw=L[0]-2*cost,hedged=L[1]-2*cost,ls=L[0]-S[0]-4*cost-sc*(hold+off)/252,lsh=L[1]-S[1]-4*cost-sc*(hold+off)/252,avg=p.median(),n=len(p),loser=p.nsmallest(n).mean())
    return pd.DataFrame(out).T
if __name__=="__main__":
    two=pd.read_pickle("/tmp/two.pkl"); two=two if isinstance(two,pd.Series) else two.iloc[:,0]
    CT=rd("cd/cty_adj.csv.gz"); CO=rd("cd/cty_open.csv.gz"); HD=CT[["SPY","IEF","HYG"]].dropna()
    A=rd("cd/cef_adj.csv.gz").reindex(HD.index); U=rd("cd/cef_usd.csv.gz").reindex(HD.index); print("closed-end funds",A.shape,"alive by year",A.resample("YE").last().notna().sum().iloc[::4].tolist())
    M=pd.read_csv(f"{R}/sd/members.csv.gz",parse_dates=["date"]); mem=lambda d:M[M.date<=d].tickers.iloc[-1].split(",")
    SA=rd("sd/close.csv.gz"); SD=rd("sd/dollars.csv.gz"); hs=CT[["SPY"]].dropna(); ix=SA.index.intersection(hs.index); SA,SD,hs=SA.loc[ix],SD.loc[ix],hs.loc[ix]
    for nm,a in (("K1 closed-end funds",(A,U,HD,0,20,.0015)),("K2 S&P losers",(SA,SD,hs,0,25,.0005))):
        kw=dict(mem=mem,lo=2015,sc=.01) if "K2" in nm else {}; T=events(*a,**kw); print("\n"+nm,"years",len(T))
        for c in ("raw","hedged","ls","lsh"): x=T[c]; print(f"  {c:7s} avg {x.mean()*100:+.2f}% median {x.median()*100:+.2f}% up {(x>0).mean():.0%} t {tt(x):.1f} worst {x.min()*100:+.1f}% last8 {x.tail(8).mean()*100:+.2f}%")
        print("  by year hedged:"," ".join(f"{y%100:02.0f}:{v*100:+.1f}" for y,v in T.hedged.items())); print("  by year raw:   "," ".join(f"{y%100:02.0f}:{v*100:+.1f}" for y,v in T.raw.items()))
        O=pd.concat([events(*a,anchor=m_,**kw) for m_ in range(1,12)]); 
        for c in ("raw","hedged","ls","lsh"): print(f"   other months {c}: avg {O[c].mean()*100:+.2f}% | gap {(T[c].mean()-O[c].mean())*100:+.2f}% t {(T[c].mean()-O[c].mean())/np.sqrt(T[c].var()/len(T)+O[c].var()/len(O)):.1f}")
    # K3
    AS="EWJ EWY EWT EWH EWA EWS EWM FXI MCHI".split(); C,O=CT["2005":],CO["2005":]; day=C/O-1; night=O/C.shift(1)-1; full=C.pct_change(fill_method=None); z=(day/day.rolling(60).std().shift(1)).clip(-2,2)[AS]; w=(-z/2).div(z.notna().sum(axis=1),axis=0)
    print()
    for lab,ret in (("next open",night),("next close",full)):
        b=pd.DataFrame({k:ret[k].rolling(250,min_periods=120).cov(ret.SPY)/ret.SPY.rolling(250,min_periods=120).var() for k in AS}).shift(1); wl=w.shift(1); hsz=(wl*b).sum(axis=1)
        for c in (2e-4,4e-4): x=(wl*ret[AS]).sum(axis=1)-hsz*ret.SPY-(2*c*(wl.abs().sum(axis=1)+hsz.abs()) if lab=="next open" else c*(wl.diff().abs().sum(axis=1)+hsz.diff().abs())); rep(f"K3 out {lab}, cost {c*1e4:.0f}bp",x["2006":],two)
    # K6
    try:
        q=pd.read_csv(f"{R}/cd/auctions.csv.gz",parse_dates=["auction_date"]); q=q[(q.auction_date<"2026-12-28")&(q.inflation_index_security.fillna("No")!="Yes")]; yr=q.original_security_term.fillna(q.security_term).astype(str).str.extract(r"(\d+)-Y")[0].astype(float); q=q[yr.isin([10,30])]; r=CT.TLT.pct_change(fill_method=None)["2003":].dropna(); p=pd.Series(0.,index=r.index); k0=0
        for d in q.auction_date:
            i=r.index.searchsorted(d); k0+=1
            if i+5<len(r)+6: p.iloc[max(0,i-4):i]-=1; p.iloc[i+1:i+6]+=1
        for c in (1e-4,2e-4): pp=p.clip(-1,1); rep(f"K6 auctions ({k0}), cost {c*1e4:.0f}bp",pp*r-pp.diff().abs().fillna(0)*c-pp.clip(upper=0).abs()*.01/252,two)
    except Exception as e: print("K6",repr(e))
    # K4
    SA=rd("sd/close.csv.gz"); SO=rd("sd/open.csv.gz"); r=SA.pct_change(fill_method=None); r=r.where(r.abs()<.5); D=pd.read_csv(f"{R}/cd/dividends.csv.gz"); D.columns=["d","t","v"]; D["d"]=pd.to_datetime(D.d,utc=True).dt.tz_localize(None).dt.normalize(); D["t"]=D.t.str.replace("-",".",regex=False); IN=pd.DataFrame(False,index=SA.index,columns=SA.columns); md=M.date.tolist()
    for i,(d,t) in enumerate(zip(M.date,M.tickers)):
        e=md[i+1] if i+1<len(md) else pd.Timestamp("2100"); IN.loc[(IN.index>=d)&(IN.index<e),[c for c in t.split(",") if c in IN]]=True
    lo=np.zeros(SA.shape,bool); sh=lo.copy(); ci={c:i for i,c in enumerate(SA.columns)}; n=0
    for d,t in zip(D.d,D.t):
        if t in ci: i=SA.index.searchsorted(d); lo[max(0,i-9):i+1,ci[t]]=1; sh[i+2:i+22,ci[t]]=1; n+=1
    inn=IN.shift(1).fillna(False).values.astype(bool); lo&=inn; sh&=inn&~lo; g=lambda m:pd.DataFrame(m,index=SA.index,columns=SA.columns).astype(float).pipe(lambda x:x.div(x.sum(axis=1).clip(lower=20),axis=0)); wl,ws=g(lo),g(sh); print()
    for c in (5e-4,1e-3): rep(f"K4 dividends ({n}) L/S cost {c*1e4:.0f}bp",((wl-ws)*r).sum(axis=1)["2015":]-((wl-ws).diff().abs().sum(axis=1)*c)["2015":]-.01/252,two)
    rep("K4 long leg minus market",((wl*r).sum(axis=1)-(r.where(IN.shift(1).fillna(False).astype(bool))).mean(axis=1))["2015":],two); rep("K4 market minus short leg",(-(ws*r).sum(axis=1)+(r.where(IN.shift(1).fillna(False).astype(bool))).mean(axis=1))["2015":],two)
    # K5
    E=pd.read_csv(f"{R}/cd/earnings.csv.gz"); dc=[c for c in E if "date" in c.lower()][0]; ts=pd.to_datetime(E[dc],utc=True).dt.tz_convert("America/New_York"); E["day"]=ts.dt.tz_localize(None).dt.normalize(); E["amc"]=ts.dt.hour>=12; E=E[E.day<"2026-12-24"].drop_duplicates(["t","day"]); print(f"\nK5 reports {len(E)}, names {E.t.nunique()}, by year",E.day.dt.year.value_counts().sort_index().to_dict())
    pre=np.zeros(SA.shape,bool); ngt=pre.copy(); dr=np.zeros(SA.shape); ov=(SO/SA.shift(1)-1); ov=ov.where(ov.abs()<.5).values; rv=r.values; spy=CT.SPY.pct_change(fill_method=None).reindex(SA.index).fillna(0); spn=(CO.SPY/CT.SPY.shift(1)-1).reindex(SA.index).fillna(0)
    for d,t,a in zip(E.day,E.t,E.amc):
        if t not in ci: continue
        i=SA.index.searchsorted(d)+int(a); j=ci[t]   # i = first session after the news
        if i<7 or i>=len(SA): continue
        pre[i-5:i,j]=1; ngt[i,j]=1; m=rv[i,j]-spy.iloc[i]
        if np.isfinite(m): dr[i+2:i+22,j]=np.sign(m)
    pre&=inn; ngt&=inn; dr*=inn; gg=lambda m,k:pd.DataFrame(m,index=SA.index,columns=SA.columns).astype(float).pipe(lambda x:x.div(x.abs().sum(axis=1).clip(lower=k),axis=0))
    for c in (5e-4,1e-3):
        w1,w2,w3=gg(pre,10),gg(ngt,10),gg(dr,20); f=lambda w,x,s:((w*x).sum(axis=1)-w.sum(axis=1)*s)["2016":]
        rep(f"K5a run-up, cost {c*1e4:.0f}bp",f(w1,r,spy)-(w1.diff().abs().sum(axis=1)*c)["2016":],two); rep("K5b report night",f(w2,pd.DataFrame(ov,index=SA.index,columns=SA.columns),spn)-(2*c*w2.sum(axis=1))["2016":],two); rep("K5b full first day",f(w2,r,spy)-(2*c*w2.sum(axis=1))["2016":],two); rep("K5c drift L/S",f(w3,r,spy)-(w3.diff().abs().sum(axis=1)*c)["2016":]-.01/252,two)
