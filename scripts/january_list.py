"""Freeze the January list: 20 worst closed-end funds of the year, ranked on the close before the buying day."""
import sys, os
sys.path.insert(0,os.path.dirname(__file__))
from cef_lazy import *
d=N-1; s=ix.get_loc(ix[ix.year==2026][0])-1; print("ranked on",ix[d].date(),"from",ix[s].date()); ok=LQ[d]&A.iloc[s].notna().values; p=(A.iloc[d]/A.iloc[s]-1)[ok].dropna(); q=p.nsmallest(20); X=np.c_[np.ones(250),sp.values[d-249:d+1]]; b=np.linalg.lstsq(X,rb[q.index].iloc[d-249:d+1].mean(axis=1).values,rcond=None)[0][1:]
o=pd.DataFrame(dict(year_return=q.round(4),usd_m_a_day=U.iloc[d-60:d].median()[q.index].round(2),close=A0.iloc[d][q.index].round(3),big_jumps=(r0[q.index].iloc[s:].abs()>.25).sum())); print("funds ranked",len(p),"median year %+.1f%%"%(p.median()*100)); print(o.to_string()); o.to_csv(f"{R}/paper/january/list.csv"); pd.Series(b,index=["SPY","IEF","HYG"]).round(3).to_csv(f"{R}/paper/january/hedge.csv",header=["short_share"]); print("hedge",b.round(2))
