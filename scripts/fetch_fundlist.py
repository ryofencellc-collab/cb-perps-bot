"""US-listed leveraged single-stock funds and their dollar volume (GitHub Actions)"""
import io, os, re, urllib.request, pandas as pd, yfinance as yf
os.makedirs("out",exist_ok=True); L=[]
for f,c in (("nasdaqlisted","Symbol"),("otherlisted","ACT Symbol")):
    x=pd.read_csv(io.StringIO(urllib.request.urlopen(f"https://www.nasdaqtrader.com/dynamic/SymDir/{f}.txt",timeout=60).read().decode()),sep="|"); x=x[x.ETF=="Y"]; L.append(pd.DataFrame(dict(fund=x[c],name=x["Security Name"])))
L=pd.concat(L).dropna(); L=L[L.name.str.contains(r"\b[123](?:\.\d+)?\s?X\b|Ultra|Bull|Bear|Leverag",case=False,regex=True)]; print(len(L)); d=yf.download(L.fund.tolist(),period="6mo",auto_adjust=False,progress=False,threads=True); u=(d["Close"]*d["Volume"]/1e6); u.round(4).to_csv("out/fund_usd.csv.gz"); L["usd_m"]=L.fund.map(u.tail(60).median()); L["first"]=L.fund.map(u.apply(lambda s:s.first_valid_index())); L.to_csv("out/funds.csv",index=False); print(L.sort_values("usd_m",ascending=False).head(60).to_string())
