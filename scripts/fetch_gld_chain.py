"""Save today's GLD option chain (30-ish and 45-ish days) for checking modeled credits. Runs on GitHub Actions."""
import os, datetime as dt, pandas as pd, yfinance as yf
os.makedirs("out",exist_ok=True); t=yf.Ticker("GLD"); px=t.history(period="5d").Close; print(px.tail(2)); L=[]
for e in t.options:
    n=(pd.Timestamp(e)-pd.Timestamp.today()).days
    if 20<=n<=50:
        c=t.option_chain(e)
        for k,d in (("put",c.puts),("call",c.calls)): L.append(d.assign(kind=k,exp=e,dte=n,spot=px.iloc[-1]))
pd.concat(L).to_csv("out/gld_chain.csv",index=False); print(len(L))
