import sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from snap_everywhere import *
from snap_real import real, grid, GR, ALL
sh=lambda z:z.mean()/z.std()*252**.5
def split(n,r,al,a=None,b=None):
    r=r[a:b]; al=al.reindex_like(r)
    for l,k in (("aligned",al==1),("against",al==0)): z=r.where(k).stack().dropna(); d=z.groupby(level=0).mean(); print(f"   {n:26s} {l}: trades {len(z):5d} per trade {z.mean()*1e4:+6.1f} bp, night t {tt(d):+.1f}")
# a) 13 stocks, minutes
Q=grid("qqqususd"); qd,qop,qF,qN,_=Q; qn=pd.Series(np.r_[qN[1:,1]/qF[:-1,388]-1,np.nan],index=qd); qc=pd.Series(qF[:,-1],index=qd).pct_change(); Rr,S,Be,Al={},{},{},{}
for t in ALL:
    GR.setdefault(t,None) or GR.__setitem__(t,grid(t+"ususd")); d,op,F,NX,vw=GR[t]; x,s=real(t); c=pd.Series(F[:,-1],index=d).pct_change(); c=c.where(c.abs()<.4); q=qc.reindex(d); b=(c.rolling(60).cov(q)/q.rolling(60).var()).clip(0,4)*.5+.75; Rr[t]=x; S[t]=s; Be[t]=b.shift(0); pc=np.r_[np.nan,F[:-1,-1]]; Al[t]=pd.Series((np.sign(F[:,329]/pc-1)==-s).astype(float),index=d).where(s.notna())
Rr,S,Be,Al=map(pd.DataFrame,(Rr,S,Be,Al)); w=np.minimum(.25,1/S.notna().sum(axis=1).replace(0,np.nan)); raw=Rr.mul(w,axis=0).sum(axis=1); net=(S*Be).mul(w,axis=0).sum(axis=1); hed=raw-net*qn.reindex(raw.index).fillna(0)-net.abs()*2e-4
print("a) our 13, since 2023"); 
for n,x in (("plain",raw),("hedged",hed)):
    y=x["2023":]; e=(1+y).cumprod(); k=y[S["2023":].notna().any(axis=1)]; print(f"   {n:7s} per risk 23-24 {sh(x['2023':'2024']):+.2f} 25-26 {sh(x['2025':]):+.2f} 2026 {sh(x['2026':]):+.2f} | ROI {(e.iloc[-1]**(252/len(y))-1)*100:.0f}% drop {(e/e.cummax()-1).min()*100:.0f}% t {tt(k):.1f} | Oct-Dec 2026 {((1+x['2026-10':]).prod()-1)*100:+.1f}% Dec {((1+x['2026-12':]).prod()-1)*100:+.1f}%")
split("our 13 since 2023",Rr,Al,"2023"); split("our 13, 2018-22",Rr,Al,"2018","2022")
# b) fresh, 5-minute
m,P,C,U=load(); names=set(C.columns); F_=funds(names); A=[t for t in F_.index if t not in OLD+SEEN]; W=[t for t in names if t not in F_.index and t not in OLD+SEEN]; r,late,bad=trades(P,C,("C",930)); s=-np.sign(late).where(r.notna()); cr=C.pct_change(fill_method=None).clip(-.4,.4); q=qc.reindex(cr.index); B=cr.apply(lambda c:(c.rolling(60,min_periods=30).cov(q)/q.rolling(60,min_periods=30).var())).clip(0,4)*.5+.75; B=B.reindex(r.index)[r.columns]
qx=pd.Series(np.r_[qN[1:,4]/qF[:-1,389]-1,np.nan],index=qd).reindex(r.index); h=r-(s*B).mul(qx,axis=0)-B*2e-4*s.abs(); mv=P(1455,"Close")/C.shift(1).reindex(r.index)[r.columns]-1; al=(np.sign(mv)==np.sign(late)).astype(float).where(r.notna())
print("b) hedged, Oct-Dec 2026"); show("our 13",h,OLD); show("FRESH WITH FUND",h,A); show("fresh WITHOUT fund",h,W)
def book(x,cols,cap): z=x[[c for c in cols if c in x]]; k=z.notna().sum(axis=1).replace(0,np.nan); return z.mul(np.minimum(cap,1/k),axis=0).sum(axis=1)
for l,x in (("plain",r),("hedged",h)): y=book(x,A,.05).iloc[:-1]; print(f"   book of fresh fund stocks, 5% each, {l}: total {((1+y).prod()-1)*100:+.1f}% t {tt(y):+.1f} worst night {y.min()*100:+.1f}%")
print("c) forced-flow check"); split("fresh with fund, plain",r[[a for a in A if a in r]],al[[a for a in A if a in al]]); split("fresh with fund, hedged",h[[a for a in A if a in h]],al[[a for a in A if a in al]]); split("without, hedged",h[[a for a in W if a in h]],al[[a for a in W if a in al]])
z=h[[a for a in A if a in h]].stack(); print("   hedged by month",{k:round(v*1e4,1) for k,v in z.groupby(z.index.get_level_values(0).strftime("%b")).mean().items()}); k=z.sort_values(ascending=False); print("   without the 1%% best trades: %+.1f bp"%(k[len(k)//100:].mean()*1e4)); pd.to_pickle((raw,hed),"/tmp/snaph.pkl")
