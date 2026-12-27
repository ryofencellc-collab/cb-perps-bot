"""Gold-only side data (runs on GitHub Actions): GVZ, leveraged/miner fund daily bars, CFTC gold positioning."""
import io, os, urllib.request, zipfile, datetime as dt
import pandas as pd, yfinance as yf
O="out"; os.makedirs(O,exist_ok=True)
def get(u):
    return urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"Mozilla/5.0"}),timeout=120).read()
for s in ("GVZCLS","DFII10"):
    try: open(f"{O}/fred_{s}.csv","wb").write(get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}")); print(s,"ok")
    except Exception as e: print(s,e)
for t in ("GLD","GDX","GDXJ","NUGT","DUST","JNUG","JDST","UGL","GLL","SLV","^GVZ","GC=F","SI=F","NEM"):
    try:
        d=yf.download(t,start="2004-01-01",auto_adjust=False,progress=False,multi_level_index=False); d.to_csv(f"{O}/{t.strip('^').replace('=','')}_1d.csv.gz"); print(t,len(d))
    except Exception as e: print(t,e)
P=[]
for y in range(2010,dt.date.today().year+1):
    try:
        z=zipfile.ZipFile(io.BytesIO(get(f"https://www.cftc.gov/files/dea/history/fut_disagg_txt_{y}.zip")))
        d=pd.read_csv(z.open(z.namelist()[0]),low_memory=False); P.append(d[d["CFTC_Contract_Market_Code"].astype(str).str.strip().isin(["088691","88691"])]); print(y,len(P[-1]))
    except Exception as e: print(y,e)
if P: pd.concat(P).to_csv(f"{O}/cot_gold.csv.gz",index=False)
