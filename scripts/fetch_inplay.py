"""About 1,500 most traded US stocks: 5-minute bars for the last 60 days plus daily bars (GitHub Actions)."""
import os, time, io, urllib.request, pandas as pd, yfinance as yf
os.makedirs("out",exist_ok=True); S=[]
for f,c in (("nasdaqlisted","Symbol"),("otherlisted","ACT Symbol")):
    x=pd.read_csv(io.StringIO(urllib.request.urlopen(f"https://www.nasdaqtrader.com/dynamic/SymDir/{f}.txt",timeout=60).read().decode()),sep="|"); x=x[(x.ETF=="N")&(x["Test Issue"]=="N")]; nm=x["Security Name"].astype(str).str.lower(); x=x[~nm.str.contains("warrant|right|unit|preferred|notes due|depositary shares each|debenture|closed|fund")]; S+=x[c].dropna().tolist()
S=sorted({s for s in S if s.isalpha() and len(s)<=5}); print("symbols",len(S)); D=[]
for j in range(0,len(S),150):
    try: d=yf.download(S[j:j+150],period="6mo",auto_adjust=False,progress=False,group_by="column",threads=True); D.append(pd.concat({k:d[k] for k in("High","Low","Close","Volume")},axis=1))
    except Exception as e: print(j,e)
    time.sleep(1.5)
D=pd.concat(D,axis=1); C,V=D["Close"],D["Volume"]; usd=(C*V).rolling(20).median().iloc[25]; ok=usd[(C.iloc[25]>5)&(V.rolling(20).mean().iloc[25]>8e5)].nlargest(1500).index.tolist(); print("chosen on early data",len(ok),D.index[25],D.shape)
D.loc[:,(slice(None),ok)].stack(level=1).astype("float32").to_csv("out/daily.csv.gz"); o=[]
for j in range(0,len(ok),40):
    try:
        d=yf.download(ok[j:j+40],period="60d",interval="5m",auto_adjust=False,prepost=False,progress=False,group_by="column",threads=True); d=d[["Open","High","Low","Close","Volume"]].stack(level=1); o.append(d.astype("float32").round(4))
    except Exception as e: print(j,e)
    time.sleep(2)
o=pd.concat(o); print("bars",len(o),o.index.get_level_values(0).min(),o.index.get_level_values(0).max(),"names",o.index.get_level_values(1).nunique()); o.to_parquet("out/m5.parquet",compression="zstd")
