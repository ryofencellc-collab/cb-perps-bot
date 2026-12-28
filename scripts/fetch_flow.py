"""Binance public archive: 1-minute close, dollar volume and signed (buyer minus seller started) dollars. Runs on GitHub Actions."""
import io, os, zipfile, urllib.request, urllib.error, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
os.makedirs("out",exist_ok=True); B="https://data.binance.vision/data/"
def get(u):
    for a in range(3):
        try: z=zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(u,timeout=60).read())); break
        except urllib.error.HTTPError as e:
            if e.code==404: return None
            if a==2: print("ERR",e.code,u); return None
        except Exception as e:
            if a==2: print("ERR",e,u); return None
    d=pd.read_csv(z.open(z.namelist()[0]),header=None,low_memory=False); d=d[pd.to_numeric(d[0],errors="coerce").notna()]; t=d[0].astype("int64"); t=np.where(t>10**14,t//1000,t); return pd.DataFrame(dict(t=(t//60000).astype("int32"),c=d[4].astype("float32"),v=d[7].astype("float32"),f=(2*d[10].astype(float)-d[7].astype(float)).astype("float32")))
def one(a):
    k,s,y=a; p="futures/um" if k=="perp" else "spot"; ms=[f"{y}-{m:02d}" for m in range(1,13)]; J=[]
    for m in ms:
        x=get(f"{B}{p}/monthly/klines/{s}/1m/{s}-1m-{m}.zip")
        if x is None and m=="2026-12": D=[get(f"{B}{p}/daily/klines/{s}/1m/{s}-1m-{m}-{q:02d}.zip") for q in range(1,29)]; D=[q for q in D if q is not None]; x=pd.concat(D) if D else None
        if x is not None: J.append(x)
    if J: x=pd.concat(J).drop_duplicates("t").sort_values("t"); x.to_parquet(f"out/{k}_{s[:-4]}_{y}.parquet",compression="zstd",index=False); print(k,s,y,len(x),pd.to_datetime(x.t.iloc[-1]*60,unit="s"))
    else: print(k,s,y,"none")
J=[("perp",s+"USDT",y) for s in "BTC ETH SOL XRP DOGE".split() for y in range(2021,2027)]+[("spot",s+"USDT",y) for s in ("BTC","ETH") for y in range(2021,2027)]
with ThreadPoolExecutor(6) as e: list(e.map(one,J))
