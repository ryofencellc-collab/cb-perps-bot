"""Managed-futures style trend on 10 ETFs, and its blend with crypto. NOTE: the blend section levers the strategy equity curve directly with no liquidation or leverage cap; its results are an artifact and are NOT used."""
import sys; sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
import numpy as np, pandas as pd
import multi_lab as M
assets = ["SPY","QQQ","IWM","TLT","IEF","GLD","XLE","XLU","XLK","XLF"]
px = pd.DataFrame({a: M.ld(a) for a in assets}).dropna()
ret = px.pct_change()
sig = {}
for a in assets:
    c = px[a]
    t1 = sum(np.sign(c.pct_change(h)).fillna(0) for h in (21,63,126,252))/4
    pv = c.diff().ewm(span=36).std()
    t3 = sum(np.tanh(((c.ewm(span=s).mean()-c.ewm(span=l).mean())/pv)/((c.ewm(span=s).mean()-c.ewm(span=l).mean())/pv).abs().ewm(span=252,min_periods=60).mean()) for s,l in ((16,48),(32,96),(64,192)))/3
    sig[a] = ((t1+t3)/2).clip(-1,1)
sig = pd.DataFrame(sig)
vol = ret.rolling(60).std()*np.sqrt(252)
w = (sig*(0.10/vol)).shift(1)/len(assets)      # each asset at 10% vol, equal risk
cta = (w*ret).sum(axis=1) - w.diff().abs().sum(axis=1)*0.0002
cta = cta[cta.index>="2004-01-01"]
print("CTA alone:", {k:round(v,3) for k,v in M.stats(cta[cta.index<M.HOLD]).items()}, "holdout", round(float((1+cta[cta.index>=M.HOLD]).prod()-1),3))
dates = M.ld("SPY").index
cr = M.engine_crypto(dates)
R = pd.concat([cr.rename("CRYPTO"), cta.rename("CTA")],axis=1)
R = R[R.index>="2017-08-01"].dropna()
print("corr crypto vs CTA:", round(R.corr().iloc[0,1],2))
rows=[]
z = R/R.std()
for wc in (1.0, 0.7, 0.5):
    for tv in (0.4, 0.8, 1.0):
        base = (wc*z.CRYPTO + (1-wc)*z.CTA)
        pv = base.rolling(126,min_periods=63).std().shift(1)*np.sqrt(252)
        r = ((tv/pv).clip(upper=50)*base).dropna()   # futures/perps are margined: no borrow cost beyond funding
        res, ho = r[r.index<M.HOLD], r[r.index>=M.HOLD]
        s=M.stats(res); b=M.bootstrap(res,n=4000)
        rows.append({"crypto_risk_share":wc,"vol":tv,**{k:round(float(v),3) for k,v in s.items()},"holdout":round(float((1+ho).prod()-1),3),
                     "P(gain>=$36.5k)":round(b["P(gain>=$36.5k)"],3),"P(loss>25%)":round(b["P(loss>25%)"],3),"median_end":round(float(b["median_end"]))})
pd.set_option("display.width",220); print(pd.DataFrame(rows).to_string(index=False))
