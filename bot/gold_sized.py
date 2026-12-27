"""Sized gold with a trend brake. One engine for the backtest, the exam and the paper run.
Decide after the close, fill at the next open. Whole shares optional."""
import numpy as np, pandas as pd
LOOKS=(20,60,120,250); LS_LOOKS=(60,120,250); TARGET=.25
def target(close,looks=LOOKS,cap=2.,short=False,tv=TARGET,span=30):
    s=sum((close>close.shift(k)).astype(float) for k in looks)/len(looks)
    if short: s=2*s-1
    vol=close.pct_change().ewm(span=span,min_periods=span).std()*np.sqrt(252)
    t=s*(tv/vol).clip(upper=cap)
    return t.where(close.shift(max(looks)).notna())
def fast(close,rate,w,cost=1e-4,lag=1):
    """fractional, close-to-close, w decided at close t and held from t+lag-1. rate = yearly Fed funds."""
    w=w.fillna(0).shift(lag); r=close.pct_change(); ch=1-w
    return w*r+ch.clip(0,1)*(rate-.003).clip(lower=0)/252+ch.clip(upper=0)*(rate+.015)/252-w.clip(upper=0).abs()*.01/252-w.diff().abs()*cost
def replay(bars,rate,w,start,cash0=10000.,slip=1e-4,whole=True):
    """bars: open, close. Order from close t filled at open t+1. Returns daily equity and the fills."""
    ix=bars.index; o,c=bars.open.values,bars.close.values; W=w.values; R=rate.reindex(ix).ffill().values
    cash,sh,eq,fills=cash0,0,[],[]; i0=ix.get_indexer([pd.Timestamp(start)],method="bfill")[0]
    for i in range(i0,len(ix)):
        d=(ix[i]-ix[i-1]).days if i>i0 else 0
        long_val=sh*c[i-1]
        if d:
            own=cash+long_val; free=min(cash,own) if sh<0 else cash   # no interest on short proceeds
            cash+=(max(free,0)*max(R[i-1]-.003,0)-max(-cash,0)*(R[i-1]+.015)-(abs(long_val)*.01 if sh<0 else 0))*d/365
        if i>i0 or True:
            tw=W[i-1]
            if tw==tw:
                own=cash+sh*c[i-1]; want=tw*own/c[i-1]; want=int(want) if whole else want
                q=want-sh
                if q:
                    p=o[i]*(1+slip*np.sign(q)); cash-=q*p; sh=want; fills.append((ix[i],q,p,sh))
        eq.append((ix[i],cash+sh*c[i],sh))
    return pd.DataFrame(eq,columns=["date","equity","shares"]).set_index("date"),pd.DataFrame(fills,columns=["date","qty","price","shares"])
