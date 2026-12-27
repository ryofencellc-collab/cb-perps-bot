import sys, os
sys.path.insert(0,os.path.dirname(__file__))
from causes import *
CT=rd("cd/cty_adj.csv.gz"); HD=CT[["SPY","IEF","HYG"]].dropna(); A0=rd("cd/cef_adj.csv.gz").reindex(HD.index); U=rd("cd/cef_usd.csv.gz").reindex(HD.index); r0=A0.pct_change(fill_method=None)
print("funds with a trading price by year",A0.resample("YE").count().gt(200).sum(axis=1).to_dict() and A0.resample("YE").count().gt(200).sum(axis=1).set_axis(range(2007,2027)).to_dict()); J=(r0.abs()>.25).stack(); J=J[J]; print("one-day moves over 25%:",len(J),"| in 2020/2008:",sum(d.year in(2008,2009,2020) for d,_ in J.index),"| list others",[(str(d.date()),t,round(float(r0.at[d,t]),2)) for d,t in J.index if d.year not in(2008,2009,2020)][:25])
bad=r0.abs()>.25; A=A0.copy(); rb=r0.where(~bad,0.); 
A=(1+rb.fillna(0)).cumprod().where(A0.notna())   # neutralise bad jumps
def line(n,T): x=T.hedged; y=T.raw; print(f"{n:44s} hedged {x.mean()*100:+.2f}% up {(x>0).mean():.0%} t {tt(x):.1f} worst {x.min()*100:+.1f}% | 2016+ {x[2016:].mean()*100:+.2f}% up {(x[2016:]>0).mean():.0%} | raw {y.mean()*100:+.2f}% worst {y.min()*100:+.1f}%")
b=dict(n=20,cost=.0015); base=events(A,U,HD,0,**b); line("base, clean data",base); line("  without 2008",base.drop(2008)); line("cost 30bp",events(A,U,HD,0,20,.003)); line("$1m+ a day only",events(A,U,HD,0,20,.0015,usd=1.)); line("a day late",events(A,U,HD,0,20,.0015,off=3))
line("all funds (400)",events(A,U,HD,0,60,.0015)); 
def winners():
    B=1/A; return None
o=[]
for off in (2,4,6,8,10,12):
    for h in (5,10,15,20,25):
        for n in (10,20,40):
            T=events(A,U,HD,0,n,.0015,off=off,hold=h); o.append((off,h,n,T.hedged.mean()*100,T.hedged[2017:].mean()*100,T.raw.mean()*100,(T.hedged>0).mean(),T.hedged.mean()*100/(off+h)))
o=pd.DataFrame(o,columns="off hold n all since17 raw up perday".split()); print("NUDGES",len(o),"positive all",(o["all"]>0).mean(),"since 2017",(o.since17>0).mean()); print(o.groupby("off")[["all","since17","raw"]].mean().round(2).T.to_string()); print(o.groupby("hold")[["all","since17","raw"]].mean().round(2).T.to_string()); print(o.groupby("n")[["all","since17"]].mean().round(2).T.to_string())
# control: average fund, winners
ix=A.index; Z=[]
for y in base.index:
    me=ix[(ix.year==y)&(ix.month==12)]; e=ix.get_loc(me[-4]); x=ix.get_loc(me[-1])+15; s=max(ix.get_loc(ix[ix.year==y][0])-1,0); p=(A.iloc[e]/A.iloc[s]-1)[(U.iloc[e-60:e].median()>.3)&(A.iloc[s:e+1].notna().mean()>.97)].dropna(); g=A.iloc[x]/A.iloc[e]-1; q=pd.qcut(p.rank(method="first"),5,labels=False); Z.append(g[p.index].groupby(q).mean())
Z=pd.DataFrame(Z,index=base.index)*100; print("RAW January by year-return fifth (0 = worst losers):",Z.mean().round(2).to_dict(),"since 2016",Z.loc[2016:].mean().round(2).to_dict()); d=Z[0]-Z[4]; print("losers minus winners avg %.2f t %.1f up %.0f%%"%(d.mean(),tt(d),(d>0).mean()*100))
# K9
sp=HD.pct_change(fill_method=None); av=rb.where(U.rolling(60).median()>.3).mean(axis=1); F=pd.concat([sp,av.rename("AVG")],axis=1).fillna(0); W=ix[(ix.to_series().dt.weekday>ix.to_series().shift(-1).dt.weekday).fillna(False).values]; W=W[W>=pd.Timestamp("2008-06-01")]; liq=U.rolling(60).median()>.3; print("\nK9 weeks",len(W)); Rn=rb.values; Fv=F.values; pos={L:np.zeros(A.shape) for L in (5,20,60)}; hb={L:np.zeros((len(ix),3)) for L in pos}
for d in W:
    i=ix.get_loc(d); 
    if i<260 or i+2>=len(ix): continue
    ok=np.where(liq.iloc[i].values&(np.isfinite(Rn[i-250:i+1]).mean(0)>.97))[0]; X=np.c_[np.ones(250),Fv[i-250:i]]; Y=np.nan_to_num(Rn[i-250:i][:,ok]); B=np.linalg.lstsq(X,Y,rcond=None)[0]; X3=X[:,:4]; B3=np.linalg.lstsq(X3,Y,rcond=None)[0][1:]; j=ix.searchsorted(W[W>d][0]) if (W>d).any() else len(ix)-1
    for L in pos:
        rs=np.nan_to_num(Rn[i-L+1:i+1][:,ok]).sum(0)-(Fv[i-L+1:i+1].sum(0)@B[1:]); k=np.argsort(rs)[:20]; pos[L][i+2:j+2,ok[k]]=.05; hb[L][i+2:j+2]=B3[:,k].mean(1)
def book(L,c): p=pos[L]; tn=np.abs(np.diff(p,axis=0,prepend=0)).sum(1); return pd.Series((p*np.nan_to_num(Rn)).sum(1)-(hb[L]*sp.fillna(0).values).sum(1)-tn*c-np.abs(np.diff(hb[L],axis=0,prepend=0)).sum(1)*2e-4,index=ix)["2008-07":]
sh=lambda z:z.mean()/z.std()*252**.5
for L in pos:
    for c in (0,.0015,.0025): x=book(L,c); print(f"  {L:2d}d cost {c*1e4:.0f}bp: 2008-16 {sh(x[:'2016']):+.2f} | 17-19 {sh(x['2017':'2019']):+.2f} 20-22 {sh(x['2020':'2022']):+.2f} 23-26 {sh(x['2023':]):+.2f} 2026 {((1+x['2026':]).prod()-1)*100:+.1f}% | 2017+ t {tt(x['2017':]):.1f} ROI {((1+x['2017':]).prod()**(252/len(x['2017':]))-1)*100:.1f}%")
    print("     turnover a week %.0f%%"%(np.abs(np.diff(pos[L],axis=0,prepend=0)).sum()/len(W)*100))
