"""New information: short volume, insiders, crypto open interest, futures positions. GitHub Actions. One part per argument."""
import io, os, sys, time, zipfile, urllib.request, urllib.error, datetime as dt, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
os.makedirs("out",exist_ok=True); UA={"User-Agent":"cb-perps-bot research ryofencellc-collab@users.noreply.github.com"}
def get(u,n=3,t=60):
    for a in range(n):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers=UA),timeout=t).read()
        except urllib.error.HTTPError as e:
            if e.code in(403,404): return None if e.code==404 else (print("403",u) if a==0 and "finra" not in u else None)
        except Exception as e:
            if a==n-1: print("ERR",e,u)
        time.sleep(1+a)
def members():
    m=pd.read_csv("sp500/S&P 500 Historical Components.csv",parse_dates=["date"]).sort_values("date"); m=m.iloc[max(0,(m.date<"2015-01-01").sum()-1):]; return {t for x in m.tickers for t in x.split(",")}
def finra():
    S=members()|{"SPY","QQQ","IWM"}; D=pd.bdate_range("2018-08-01","2026-12-24")
    def one(d):
        b=get(f"https://cdn.finra.org/equity/regsho/daily/CNMSshvol{d:%Y%m%d}.txt")
        if not b: return None
        x=pd.read_csv(io.BytesIO(b),sep="|",usecols=["Symbol","ShortVolume","TotalVolume"],dtype={"Symbol":str}).dropna(); x=x[x.Symbol.str.replace("/",".").isin(S)]; return pd.Series((x.ShortVolume/x.TotalVolume).values.astype("float32"),index=x.Symbol.str.replace("/","."),name=d)
    with ThreadPoolExecutor(6) as e: R=[r for r in e.map(one,D) if r is not None]
    X=pd.concat(R,axis=1).T; X.round(4).to_csv("out/shortshare.csv.gz"); print("finra days",len(X),"names",X.shape[1])
def insiders():
    S=members(); O=[]
    for y in range(2014,2027):
        for q in range(1,5):
            b=get(f"https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{y}q{q}_form345.zip",t=180); time.sleep(.5)
            if not b: print("no",y,q); continue
            z=zipfile.ZipFile(io.BytesIO(b)); rd=lambda f,c:pd.read_csv(z.open(f),sep="\t",usecols=c,dtype=str,on_bad_lines="skip"); s=rd("SUBMISSION.tsv",["ACCESSION_NUMBER","FILING_DATE","ISSUERTRADINGSYMBOL","DOCUMENT_TYPE"]); s["t"]=s.ISSUERTRADINGSYMBOL.str.upper().str.replace("-",".").str.strip(); s=s[s.t.isin(S)&(s.DOCUMENT_TYPE=="4")]; n=rd("NONDERIV_TRANS.tsv",["ACCESSION_NUMBER","TRANS_DATE","TRANS_CODE","TRANS_SHARES","TRANS_PRICEPERSHARE"]); n=n[n.TRANS_CODE.isin(["P","S"])]; o=rd("REPORTINGOWNER.tsv",["ACCESSION_NUMBER","RPTOWNERCIK","RPTOWNER_RELATIONSHIP"]).drop_duplicates("ACCESSION_NUMBER"); O.append(s.merge(n,on="ACCESSION_NUMBER").merge(o,on="ACCESSION_NUMBER").drop(columns=["ISSUERTRADINGSYMBOL","DOCUMENT_TYPE"]))
    if O: x=pd.concat(O); x.to_csv("out/insiders.csv.gz",index=False); print("insider rows",len(x),x.TRANS_CODE.value_counts().to_dict())
def oi():
    B="https://data.binance.vision/data/futures/um/daily/metrics/"
    for s in "BTC ETH SOL XRP DOGE".split():
        def one(d):
            b=get(f"{B}{s}USDT/{s}USDT-metrics-{d:%Y-%m-%d}.zip")
            if not b: return None
            x=pd.read_csv(zipfile.ZipFile(io.BytesIO(b)).open(f"{s}USDT-metrics-{d:%Y-%m-%d}.csv")); return pd.DataFrame(dict(t=pd.to_datetime(x.create_time).astype("datetime64[s]").astype("int64")//60,oi=x.sum_open_interest.astype("float32"),crowd=x.count_long_short_ratio.astype("float32"),top=x.sum_toptrader_long_short_ratio.astype("float32")))
        with ThreadPoolExecutor(12) as e: R=[r for r in e.map(one,pd.date_range("2021-06-01","2026-12-27")) if r is not None]
        x=pd.concat(R).drop_duplicates("t").sort_values("t"); x.to_parquet(f"out/oi_{s}.parquet",compression="zstd",index=False); print("oi",s,len(R),"days",len(x))
def cot():
    O=[]
    for y in range(2005,2027):
        b=get(f"https://www.cftc.gov/files/dea/history/deacot{y}.zip",t=120)
        if not b: print("no cot",y); continue
        z=zipfile.ZipFile(io.BytesIO(b)); x=pd.read_csv(z.open(z.namelist()[0]),low_memory=False); x.columns=[c.strip() for c in x]; c=lambda k:[a for a in x if all(q in a.lower() for q in k)][0]; O.append(pd.DataFrame(dict(name=x[c(["market","exchange"])],code=x[c(["contract market code"])].astype(str).str.strip(),d=x[c(["as of date","yyyy-mm-dd"])],oi=x[c(["open interest","(all)"])],cl=x[c(["commercial positions-long (all)"])],cs=x[c(["commercial positions-short (all)"])],nl=x[c(["noncommercial positions-long (all)"])],ns=x[c(["noncommercial positions-short (all)"])])))
    x=pd.concat(O); x.to_csv("out/cot.csv.gz",index=False); print("cot rows",len(x),x.d.min(),x.d.max())
globals()[sys.argv[1]]()
