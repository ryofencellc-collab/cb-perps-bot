"""Daily close and end-of-day long/short account ratios for fresh coins (Binance public archive, GitHub Actions). argument: part 0-5"""
import io, os, sys, zipfile, urllib.request, urllib.error, time, pandas as pd
from concurrent.futures import ThreadPoolExecutor
C="BNB ADA AVAX DOT LTC LINK MATIC LUNA FTM ATOM NEAR SAND MANA AXS GALA FIL EOS ETC BCH TRX XLM ALGO VET THETA ICP AAVE UNI SUSHI CRV COMP 1000SHIB FTT SRM RUNE WAVES ZEC DASH XMR IOTA NEO KSM EGLD HBAR ONE CHZ ENJ DYDX OMG BTC ETH SOL XRP DOGE".split()[int(sys.argv[1])::6]; B="https://data.binance.vision/data/futures/um/"; os.makedirs("out",exist_ok=True); O=[]
def get(u):
    for a in range(4):
        try: return zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(u,timeout=40).read()))
        except urllib.error.HTTPError as e:
            if e.code==404: return None
        except Exception: pass
        time.sleep(1+a)
def clean(z): x=pd.read_csv(z.open(z.namelist()[0]),header=None,low_memory=False); return x[pd.to_numeric(x[0],errors="coerce").notna()]
for c in C:
    s=c+"USDT"; K=[]; F=[]
    def m(p): return get(f"{B}monthly/klines/{s}/1d/{s}-1d-{p}.zip"),get(f"{B}monthly/fundingRate/{s}/{s}-fundingRate-{p}.zip")
    with ThreadPoolExecutor(8) as e: R=list(e.map(m,[f"{y}-{q:02d}" for y in range(2021,2027) for q in range(1,13)]))
    for a,f in R:
        if a: x=clean(a); K.append(pd.DataFrame(dict(d=pd.to_datetime(pd.to_numeric(x[0]).astype("int64")//10**(3 if len(str(int(x[0].iloc[0])))<15 else 6),unit="s"),close=x[4].astype(float),usd=x[7].astype(float))))
        if f: x=clean(f); F.append(pd.DataFrame(dict(d=pd.to_datetime(pd.to_numeric(x[0]).astype("int64")//1000,unit="s").dt.normalize(),fund=x[2].astype(float))))
    def d1(d):
        z=get(f"{B}daily/klines/{s}/1d/{s}-1d-{d:%Y-%m-%d}.zip")
        if z: x=clean(z); return pd.DataFrame(dict(d=[d],close=x[4].astype(float).values,usd=x[7].astype(float).values))
    with ThreadPoolExecutor(8) as e: K+=[k for k in e.map(d1,pd.date_range("2026-12-01","2026-12-27")) if k is not None]
    def me(d):
        z=get(f"{B}daily/metrics/{s}/{s}-metrics-{d:%Y-%m-%d}.zip")
        if z is None: return None
        x=pd.read_csv(z.open(z.namelist()[0])); x=x[x.create_time.astype(str).str[:10]==f"{d:%Y-%m-%d}"].sort_values("create_time")
        if not len(x): return None
        x=x.iloc[-1]; return dict(d=d,stamp=str(x.create_time),crowd=x.count_long_short_ratio,topacc=x.count_toptrader_long_short_ratio,toppos=x.sum_toptrader_long_short_ratio,oi=x.sum_open_interest)
    with ThreadPoolExecutor(24) as e: M=[k for k in e.map(me,pd.date_range("2021-10-01","2026-12-27")) if k]
    if not K or not M: print(c,"no data",len(K),len(M)); continue
    k=pd.concat(K).drop_duplicates("d").set_index("d"); x=k.join(pd.DataFrame(M).set_index("d"),how="outer")
    if F: x=x.join(pd.concat(F).groupby("d").fund.sum())
    x["coin"]=c; O.append(x); print(c,len(k),len(M),x.index[0].date(),x.close.last_valid_index().date(),flush=True)
pd.concat(O).to_csv(f"out/crowd_{sys.argv[1]}.csv.gz")
