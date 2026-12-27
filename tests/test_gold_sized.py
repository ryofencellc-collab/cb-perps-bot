import numpy as np, pandas as pd
from bot.gold_sized import target, replay, fast
def bars(o,c): return pd.DataFrame(dict(open=o,close=c),index=pd.bdate_range("2026-01-05",periods=len(c)),dtype=float)
def test_fill_is_next_open_and_whole_shares():
    b=bars([100,110,120],[105,115,125]); z=pd.Series(0.,index=b.index)
    e,f=replay(b,z,pd.Series([1.,1.,1.],index=b.index),b.index[1],1000.,slip=0)
    assert f.iloc[0].price==110 and f.iloc[0].qty==9               # 1000/105 = 9 shares, filled at 110
    assert abs(e.equity.iloc[0]-(1000+9*(115-110)))<1e-9
def test_short_gains_when_price_falls():
    b=bars([100,100,90],[100,95,80]); z=pd.Series(0.,index=b.index)
    e,f=replay(b,z,pd.Series([-.5]*3,index=b.index),b.index[1],1000.,slip=0)
    assert f.iloc[0].qty==-5 and e.equity.iloc[-1]>1050
def test_no_lookahead():
    rng=np.random.default_rng(0); c=pd.Series(100*np.exp(np.cumsum(rng.normal(0,.01,600))),index=pd.bdate_range("2020-01-01",periods=600))
    d=c.copy(); d.iloc[500:]*=3
    assert np.allclose(target(c).iloc[251:500],target(d).iloc[251:500])
    z=pd.Series(0.,index=c.index); assert np.allclose(fast(c,z,target(c)).iloc[252:500],fast(d,z,target(d)).iloc[252:500])
def test_target_limits():
    c=pd.Series(np.linspace(100,200,400),index=pd.bdate_range("2020-01-01",periods=400)); assert target(c).max()<=2 and target(c,cap=1.).max()<=1
    assert target(c[::-1].set_axis(c.index)).iloc[-1]==0
