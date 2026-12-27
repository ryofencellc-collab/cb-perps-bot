"""Every stock that was in the S&P 500 at any time since 2015 (point-in-time list from github.com/fja05680/sp500). Runs on GitHub Actions."""
import os, json, time, urllib.request, urllib.parse, io, numpy as np, pandas as pd, yfinance as yf
get=lambda u:urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"gha"}),timeout=60).read()
n=[x["name"] for x in json.loads(get("https://api.github.com/repos/fja05680/sp500/contents"))]; f=sorted(x for x in n if "Historical Components" in x and x.endswith(".csv"))[-1]
m=pd.read_csv(io.BytesIO(get("https://raw.githubusercontent.com/fja05680/sp500/master/"+urllib.parse.quote(f))),parse_dates=["date"]).sort_values("date"); i=max(0,(m.date<"2015-01-01").sum()-1); m=m.iloc[i:]
T=sorted({t for x in m.tickers for t in x.split(",")}); print(f,len(T)); os.makedirs("out",exist_ok=True); m.to_csv("out/members.csv.gz",index=False); P={k:{} for k in("Open","Close","Adj Close","Volume")}
def pull(ts):
    d=yf.download([t.replace(".","-") for t in ts],start="2014-01-01",auto_adjust=False,progress=False,group_by="column",threads=True)
    for t in ts:
        y=t.replace(".","-")
        try:
            if d["Close"][y].notna().sum()>30:
                for k in P: P[k][t]=d[k][y]
        except KeyError: pass
for j in range(0,len(T),60): pull(T[j:j+60]); time.sleep(2)
miss=[t for t in T if t not in P["Close"]]; [pull(miss[j:j+30]) for j in range(0,len(miss),30)]; miss=[t for t in T if t not in P["Close"]]; print("got",len(P["Close"]),"missing",len(miss),miss)
C,A,O,V=(pd.DataFrame(P[k]) for k in("Close","Adj Close","Open","Volume")); C=C.apply(pd.to_numeric,errors="coerce"); k=A/C
A.astype("float32").round(4).to_csv("out/close.csv.gz"); (O*k).astype("float32").round(4).to_csv("out/open.csv.gz"); (V*C/1e6).astype("float32").round(1).to_csv("out/dollars.csv.gz"); print(A.shape,A.index[-1])
