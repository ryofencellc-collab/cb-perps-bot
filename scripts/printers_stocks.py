import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from printers2026 import *
rs=lambda n:pd.read_csv(f"{ROOT}/sd/{n}.csv.gz",index_col=0,parse_dates=True)
C,O,DV=rs("close"),rs("open"),rs("dollars"); C=C[C.notna().sum(axis=1)>100]; O=O.reindex(C.index); DV=DV.reindex(C.index); SI=C.index; F=FF.reindex(SI).ffill()
m=pd.read_csv(f"{ROOT}/sd/members.csv.gz",parse_dates=["date"]).drop_duplicates("date",keep="last").set_index("date"); mem=pd.DataFrame(False,index=m.index,columns=C.columns); tot=m.tickers.str.split(",").str.len()
for d,t in m.tickers.items(): s=[x for x in t.split(",") if x in mem.columns]; mem.loc[d,s]=True
MEM=mem.reindex(SI,method="ffill").fillna(False).astype(bool)&C.notna(); COV=(MEM.sum(axis=1)/tot.reindex(SI,method="ffill"))
R1=C.pct_change(fill_method=None); bad=(R1.abs()>.6); ON=(O/C.shift(1)-1).where(~bad,0).clip(-.5,.5).fillna(0); ID=(C/O-1).where(~bad,0).clip(-.5,.5).fillna(0)
me=pd.Series(SI,index=SI).groupby([SI.year,SI.month]).transform("max").values==SI; we=(pd.Series(SI,index=SI).shift(-1).dt.isocalendar().week.values!=pd.Series(SI,index=SI).dt.isocalendar().week.values)
def hold(W,when): return W[when].reindex(SI).ffill().fillna(0)
def sim(W,cost=5e-4):
    """W = target decided at close t, traded at the open of t+1"""
    new=W.shift(1).fillna(0); old=W.shift(2).fillna(0); T=(new-old).abs().sum(axis=1); L=new.clip(lower=0).sum(axis=1); S=-new.clip(upper=0).sum(axis=1); ch=1-L
    return (old*ON).sum(axis=1)+(new*ID).sum(axis=1)-T*cost+ch.clip(0,1)*F.sub(.003).clip(lower=0)/252+ch.clip(upper=0)*(F+.015)/252-S*.01/252
def pick(sig,n,asc=False,ok=None):
    s=sig.where(MEM if ok is None else MEM&ok); rk=s.rank(axis=1,ascending=asc); return (rk<=n)/float(n)
def events(ev,h,sgn,per=.05):
    W=ev.astype(float).rolling(h,min_periods=1).max().fillna(0); k=W.sum(axis=1); return sgn*W.mul(np.minimum(per,1/k.replace(0,np.nan)).fillna(0),axis=0)
def books():
    mom=C.shift(21)/C.shift(252)-1; r21=C/C.shift(21)-1; r5=C/C.shift(5)-1; ma=C.rolling(200).mean(); B={}
    B["S1 momentum 20"]=hold(pick(mom,20),me); B["S2 momentum L-S"]=B["S1 momentum 20"]-hold(pick(mom,20,True),me); B["S3 1-month leaders"]=hold(pick(r21,20),we); B["S4 week losers bounce"]=hold(pick(r5,20,True,C>ma),we)
    gap=O/C.shift(1)-1; dv=DV/DV.rolling(20).mean().shift(1); up=(gap>.05)&(dv>2)&(C>O)&MEM&~bad; dn=(gap<-.05)&(dv>2)&(C<O)&MEM&~bad
    B["S5 good-news jumps"]=events(up,20,1); B["S6 bad-news shorts"]=events(dn,20,-1); B["S7 both news sides"]=B["S5 good-news jumps"]+B["S6 bad-news shorts"]
    hi=C>=C.rolling(252).max()*.98; B["S8 near yearly high"]=hold(pick(mom,20,False,hi),me); B["S9 month losers bounce"]=hold(pick(r21,20,True),me); B["ALL members equal"]=hold(MEM.div(MEM.sum(axis=1),axis=0),me); return B
if __name__=="__main__":
    print("share of true members with prices:",{y:f"{COV[str(y)].mean()*100:.0f}%" for y in range(2015,2027)}); B=books(); Q={k:sim(W)["2016":] for k,W in B.items()}; Q["SPY"]=WD.SPY.pct_change()["2016":]
    ex="SHY IEF TLT TIP LQD HYG EMB MUB BND UUP FXE FXY FXB FXA FXC DBMF KMLM CTA BITO USMV".split(); px=WD.drop(columns=ex); s=strength(px)[0]; w=((s.rank(axis=1,ascending=False)<=5)&(s>0))/5.; q,_=book(px,w,5e-4,None,1.,every="W"); Q["F1 fund leaders fixed"]=q["2016":]
    T=pd.DataFrame([line(k,q) for k,q in Q.items()]); print(T.round(2).to_string(index=False,formatters={c:"{:.0f}".format for c in ["ROI","drop"]+[str(y) for y in range(2018,2027)]})); T.to_csv(f"{ROOT}/reports/printers_stocks.csv",index=False)
    pre=pd.Series({k:(lambda x:x.mean()/x.std()*np.sqrt(252))((q-FF.reindex(q.index)/252)["2016":"2025"]) for k,q in Q.items()}).sort_values(ascending=False); y=T.set_index("name"); print("\nrank to Dec 2025 -> 2026:"); [print(f"  {k:24s} {pre[k]:+.2f} -> {y.loc[k,'2026']:+.0f}%") for k in pre.index]
    pd.DataFrame(Q).to_pickle("/tmp/stockbooks.pkl"); g=lambda W:{k:round(v,3) for k,v in W.iloc[-1].loc[lambda z:z!=0].items()}; print("S1 now",list(g(B["S1 momentum 20"]))); print("S5 now",list(g(B["S5 good-news jumps"]))); print("S6 now",list(g(B["S6 bad-news shorts"])))
