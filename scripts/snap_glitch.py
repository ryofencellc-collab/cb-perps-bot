import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from snap_combo import *
rs=lambda n:pd.read_csv(f"{R}/sd/{n}.csv.gz",index_col=0,parse_dates=True); C,O=rs("close"),rs("open")
def off(t,m1=379,thx=.05,m0=329,how="oo",cost=2e-4,need=True):
    """signal minutes m0->m1; entry official close; exit official open (oo) or real 09:31 scaled (om)"""
    T=t.upper()
    if T not in C: return None
    d,op,F,NX,vw=GR[t]; cl=F[:,-1]; pc=np.r_[np.nan,cl[:-1]]; mv=F[:,m0]/pc-1; late=F[:,m1]/NX[:,m0]-1; c=C[T].reindex(d); o=O[T].shift(-1).reindex(C.index).reindex(d)
    nx=(o/c-1).values if how=="oo" else np.r_[NX[1:,1]/F[1:,0],np.nan]*(o/c).values-1
    ok=(np.abs(mv)>=thx)&(np.abs(mv)<.35)&(late!=0)&np.isfinite(nx)&(np.abs(nx)<.5); return pd.Series(np.where(ok,-np.sign(late)*nx-2*cost,np.nan),index=d)
def go(T,**k): return pd.DataFrame({t:s for t in T if (s:=off(t,**k)) is not None})
if __name__=="__main__":
    t="nvda"; d,op,F,NX,vw=GR[t]; x=pd.concat([pd.Series(F[:,-1],index=d).pct_change(),C[t.upper()].pct_change()],axis=1).dropna()["2023":]; print("minute close vs official close, daily change link %.5f, typical gap %.1f bp"%(x.corr().iloc[0,1],(x.iloc[:,0]-x.iloc[:,1]).abs().median()*1e4)); print("have official prices:",[t for t in ALL if t.upper() in C])
    for nm,T in (("used before",OLD),("FRESH",NEW),("ALL heavy",ALL)):
        for lab,k in (("signal to 15:50, official close->open",{}),("signal to 15:50, close->09:31",dict(how="om")),("signal to 15:45, close->open",dict(m1=374)),("signal to 15:30, close->open",dict(m1=359)),("signal full, close->open",dict(m1=389))): rep(f"{nm} {lab}",go(T,**k))
    # does the size of the move into the close matter, as the theory says?
    A=[]; 
    for t in ALL:
        if t.upper() not in C: continue
        d,op,F,NX,vw=GR[t]; cl=F[:,-1]; pc=np.r_[np.nan,cl[:-1]]; mv=F[:,329]/pc-1; late=F[:,379]/NX[:,329]-1; y=(O[t.upper()].shift(-1).reindex(C.index).reindex(d)/C[t.upper()].reindex(d)-1).values; A.append(pd.DataFrame(dict(mv=mv,late=late,y=y),index=d))
    A=pd.concat(A).dropna(); A=A[A.y.abs()<.5]
    for a,b in (("2017","2022"),("2023","2026")):
        Z=A[(A.index>=a)&(A.index<str(int(b)+1))]; Z=Z[Z.mv.abs()>=.05]; same=np.sign(Z.mv)==np.sign(Z.late); print(a,b,"late move WITH the day's move (funds pushing): fade %+.0fbp n%d | AGAINST it: fade %+.0fbp n%d"%((-np.sign(Z.late)*Z.y)[same].mean()*1e4,same.sum(),(-np.sign(Z.late)*Z.y)[~same].mean()*1e4,(~same).sum()), "| simply fading the whole day %+.0fbp"%((-np.sign(Z.mv)*Z.y).mean()*1e4))
