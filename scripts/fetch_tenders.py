"""Issuer tender offers with odd-lot priority, from SEC EDGAR full-text search. Runs on GitHub Actions."""
import json, os, re, time, html, urllib.parse, urllib.request, collections
UA={"User-Agent":"cb-perps-bot research ryofencellc-collab@users.noreply.github.com"}; os.makedirs("out",exist_ok=True)
def get(u,n=4):
    for i in range(n):
        try: time.sleep(.15); return urllib.request.urlopen(urllib.request.Request(u,headers=UA),timeout=60).read()
        except Exception as e: err=e; time.sleep(2*(i+1))
    print("fail",u[:120],err); return b""
txt=lambda b:re.sub(r"\s+"," ",html.unescape(re.sub(r"<[^>]+>"," ",b.decode("utf8","ignore")))).replace("\u201c",'"').replace("\u201d",'"')
F={}
for y in range(2018,2027):
    for form in ("SC TO-I","SC TO-I/A"):
        for fr in range(0,1000,100):
            q=urllib.parse.urlencode({"q":'"odd lots"' if form=="SC TO-I" else '"tender offer" "purchase price" "accepted for"',"forms":form,"dateRange":"custom","startdt":f"{y}-01-01","enddt":f"{y}-12-31","from":fr}); b=get("https://efts.sec.gov/LATEST/search-index?"+q)
            try: h=json.loads(b)["hits"]["hits"]
            except Exception: h=[]
            for x in h: s=x["_source"]; F[x["_id"]]=dict(form=s.get("form") or s.get("root_forms"),date=s["file_date"],cik=s["ciks"][0],name=s["display_names"][0],type=s.get("file_type"))
            if len(h)<100: break
print("hits",len(F),collections.Counter(str(v["form"])[:12] for v in F.values()))
by=collections.defaultdict(list)
for i,v in F.items(): by[(v["cik"],i.split(":")[0])].append((i,v))
init=[(c,a,L) for (c,a),L in by.items() if any(str(v["form"]).strip()=="SC TO-I" for _,v in L)]; print("initial filings",len(init)); O=[]
for c,a,L in init:
    L.sort(key=lambda z:("(a)(1)(A)" not in str(z[1]["type"]).upper().replace("(I)","(A)"),str(z[1]["type"]))); best=None
    for i,v in L[:3]:
        t=txt(get(f"https://www.sec.gov/Archives/edgar/data/{int(c)}/{a.replace('-','')}/{i.split(':')[1]}"))
        r=re.search(r"not (?:less|lower) than (?:US)?\$ ?([\d.,]+\d)[^$]{0,90}(?:nor|and not|or) (?:greater|more|higher) than (?:US)?\$ ?([\d.,]+\d)",t[:60000]) or re.search(r"\$ ?([\d.,]+\d) (?:to|and) \$ ?([\d.,]+\d) per share",t[:20000]); p=re.search(r"(?:purchase price|price) (?:of|equal to) (?:US)?\$ ?([\d.,]+\d) (?:net )?per (?:share|unit)",t[:60000],re.I)
        e=re.search(r"EXPIRE[^.]{0,160}?((?:JANUARY|FEBRUARY|MARCH|APRIL|MAY|JUNE|JULY|AUGUST|SEPTEMBER|OCTOBER|NOVEMBER|DECEMBER) \d{1,2}, ?20\d\d)",t[:80000],re.I); tk=re.search(r"\(([A-Z]{1,5})(?:,[^)]*)?\)",v["name"]); od=bool(re.search(r"fewer than 100|less than 100|99 or fewer",t)); last=re.search(r"(?:closing|last reported|reported sale)[^$]{0,200}\$ ?([\d.,]+\d)",t[:80000])
        d=dict(cik=c,acc=a,name=v["name"],ticker=tk.group(1) if tk else None,filed=v["date"],lo=r.group(1) if r else (p.group(1) if p else None),hi=r.group(2) if r else (p.group(1) if p else None),kind="dutch" if r else "fixed" if p else None,exp=e.group(1) if e else None,odd=od,last=last.group(1) if last else None,doc=i)
        if d["lo"] and d["exp"]: best=d; break
        best=best or d
    O.append(best)
print("parsed",len(O),"with price+date",sum(bool(o["lo"] and o["exp"]) for o in O),"odd",sum(o["odd"] for o in O))
for o in O:
    if not (o["lo"] and o["odd"]): continue
    s=json.loads(get(f"https://data.sec.gov/submissions/CIK{int(o['cik']):010d}.json") or b"{}"); r=s.get("filings",{}).get("recent",{}); tk=s.get("tickers") or []; o["ticker"]=o["ticker"] or (tk[0] if tk else None); o["exch"]=s.get("exchanges"); am=[(r["accessionNumber"][k],r["filingDate"][k]) for k in range(len(r.get("form",[]))) if r["form"][k]=="SC TO-I/A" and o["filed"]<=r["filingDate"][k]<=str(int(o["filed"][:4])+1)+o["filed"][4:]]; o["finals"]=[]; o["term"]=False
    for a,dt in sorted(am,key=lambda z:z[1])[:14]:
        ix=json.loads(get(f"https://www.sec.gov/Archives/edgar/data/{int(o['cik'])}/{a.replace('-','')}/index.json") or b"{}"); T=" ".join(txt(get(f"https://www.sec.gov/Archives/edgar/data/{int(o['cik'])}/{a.replace('-','')}/{f['name']}"))[:60000] for f in ix.get("directory",{}).get("item",[]) if f["name"].lower().endswith((".htm",".txt")) and "index" not in f["name"].lower() and int(f.get("size") or 0)<900000 and not re.match(r"\d{10}-",f["name"]))
        for g in re.findall(r"(?:accept\w*|purchase[sd]?|paid|pay|acquire[sd]?|repurchase[sd]?)[^$]{0,260}?(?:at|for)[^$]{0,60}\$ ?([\d,]+\.\d\d) per share",T): o["finals"].append((dt,g))
        if re.search(r"(?:has |was |been |hereby )terminat\w+ (?:the|its) (?:tender )?offer|offer (?:has been|was) (?:terminated|withdrawn)",T,re.I): o["term"]=dt
        x=re.search(r"extend\w*[^.]{0,200}?((?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}, 20\d\d)",T); o["ext"]=x.group(1) if x else o.get("ext")
json.dump(O,open("out/tenders.json","w"),indent=0); print("finals",sum(bool(o.get("finals")) for o in O),"terminated",sum(bool(o.get("term")) for o in O))
import yfinance as yf, pandas as pd
P={}
for t in sorted({o["ticker"] for o in O if o.get("ticker") and o["odd"] and o["lo"]})+["SEER","GTE","BARK"]:
    try:
        d=yf.download(t,start="2017-12-01",auto_adjust=False,progress=False,multi_level_index=False)
        if len(d): P[t]=d["Close"]
    except Exception as e: print(t,e)
X=pd.DataFrame(P); X.round(4).to_csv("out/tender_prices.csv.gz"); print("prices",X.shape); print(X[["SEER","GTE","BARK"]].tail(3))
