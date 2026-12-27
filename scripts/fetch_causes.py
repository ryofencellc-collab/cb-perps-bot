"""Closed-end funds, country funds, dividends, earnings dates, Treasury auctions (runs on GitHub Actions)."""
import os, time, json, urllib.request, urllib.parse, pandas as pd, yfinance as yf
CEF=("PDI PTY PCN PHK PFN PFL PDO PAXS PCM PMF PML PMX PCQ PCK PZC PNF PNI PYN NEA NVG NAD NZF NAC NAN NKX NRK NMZ NVP NUV NXP NIM NMI NMT NMS NPV NQP NOM NCA NRO NBB NBH NBXG NML NHS NRGX JPC JPI JPS JFR JRO JSD JQC JGH JRI JLS JMM JCE JRS JTA JTD DIAX SPXX QQQX BXMX EXG ETY ETV ETW ETG ETO ETJ ETB EOI EOS EVV EVT EVG EFT EFR EIM EVN ENX EOT EVF ETX "
"BDJ BOE BGY CII BME BMEZ BST BSTZ BIGZ ECAT BCAT BTZ BGT BHK BIT BKT BLW BTA BFK BFZ BNY BKN BLE BYM MHD MHN MUA MUC MUE MUI MUJ MVF MVT MQY MQT MYD MYI MYN MIY MPA MFL MFT HYT EGF FRA DSU BGR BCX BUI GUT GAB GDV GGT GRX GNT GGZ GCV GDL ECF BCV ADX PEO USA ASG ASA CEF CET CGO CCD CHI CHY CHW CSQ CPZ "
"DNP DPG DSE DTF DUC DSM DMF DHF DHY LEO UTF UTG RNP RQI RFI PSF PTA LDP PDT HTD HPI HPF HPS HTY HEQ JHS JHI AWF AFB AWP AOD AGD ACP ACV NFJ NIE NCV NCZ AIO CBH TEI TDF FT FTF GIM EMF EMD EMO EDD EDF ESD IFN IIF IRL IGD IGA IGR IDE IAE IHD IAF INSI "
"VGM VKQ VKI VMO VPV VTN VCV VVR VBF VLT VGI IQI IIM OIA KTF KSM KMM MMU MNP MTT MHF MIN MMD MCR MGF MFM MXE MXF MCI MPV MCN SBI SCD SOR SPE SPPP SWZ TY TPZ TTP TYG NTG CTR NDP KYN KMF FMN FMY FPF FIF FFA FTHY FSD FMO FEN FEI FPL FAM FCT FCO FAX FEO FGB HIO HIX HYB HYI HNW ISD GHY GOF GBAB GPM RCS RVT RMT RGT PGP PGZ PIM PMM PMO PPT PHD PHT PCF PAI WIA WIW WDI WEA THQ THW HQH HQL TWN TSI BWG BGH BGX BSL BGB BRW BANX CIF CXH CXE CMU CEV CIK CLM CRF DBL DLY DEX DFP DCF DDF EAD ECC ERC ERH ERIC JOF JEQ KF KIO LGI MEGI MGU MAV MIO MSD MSP OXLC OPP PFD PFO FFC FLC RIV RMMZ RFMZ SRV STK SZC THW VFL XFLT ZTR").split()
CTY="SPY QQQ IEF TLT SHY IEI HYG MUB LQD EEM EFA EWJ EWY EWT EWH EWA EWS EWM FXI MCHI ASHR KWEB INDA EPI EWZ EWW EWC EWG EWU EWQ EWI EWP EWL EWN EWD".split()
os.makedirs("out",exist_ok=True)
def get(l,start,name,ks=("Open","Close","Adj Close","Volume")):
    P={k:{} for k in ks}; l=list(dict.fromkeys(l))
    def pull(ts):
        d=yf.download(ts,start=start,auto_adjust=False,progress=False,group_by="column",threads=True)
        for t in ts:
            try:
                if d["Close"][t].notna().sum()>100:
                    for k in P: P[k][t]=d[k][t]
            except KeyError: pass
    for j in range(0,len(l),50): pull(l[j:j+50]); time.sleep(2)
    m=[t for t in l if t not in P["Close"]]; [pull(m[j:j+20]) for j in range(0,len(m),20) if len(m[j:j+20])>1]; print(name,"got",len(P["Close"]),"missing",[t for t in l if t not in P["Close"]])
    A,C,O=(pd.DataFrame(P[k]) for k in("Adj Close","Close","Open")); V=pd.DataFrame(P["Volume"]); A.astype("float32").round(4).to_csv(f"out/{name}_adj.csv.gz"); (O*A/C).astype("float32").round(4).to_csv(f"out/{name}_open.csv.gz"); (V*C/1e6).astype("float32").round(3).to_csv(f"out/{name}_usd.csv.gz")
get(CEF,"2003-01-01","cef"); get(CTY,"2003-01-01","cty")
try:
    R=[];p=1
    while True:
        u="https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query?"+urllib.parse.urlencode({"fields":"security_type,security_term,original_security_term,announcemt_date,auction_date,issue_date,reopening,inflation_index_security,floating_rate,offering_amt","filter":"security_type:in:(Note,Bond),auction_date:gte:2003-01-01","page[size]":"1000","page[number]":str(p),"sort":"auction_date"}); d=json.load(urllib.request.urlopen(u,timeout=60)); R+=d["data"]
        if p>=d["meta"]["total-pages"]: break
        p+=1
    pd.DataFrame(R).to_csv("out/auctions.csv.gz",index=False); print("auctions",len(R))
except Exception as e: print("AUCTIONS FAILED",e)
m=pd.read_csv("sp500/S&P 500 Historical Components.csv",parse_dates=["date"]).sort_values("date"); m=m.iloc[max(0,(m.date<"2015-01-01").sum()-1):]; T=sorted({t for x in m.tickers for t in x.split(",")}); D=[]
for j in range(0,len(T),60):
    y=[t.replace(".","-") for t in T[j:j+60]]
    try:
        d=yf.download(y,start="2014-01-01",auto_adjust=False,actions=True,progress=False,group_by="column",threads=True)["Dividends"]; s=d.stack(); D.append(s[s>0])
    except Exception as e: print("div",j,e)
    time.sleep(2)
pd.concat(D).rename("div").to_csv("out/dividends.csv.gz"); print("dividends",sum(map(len,D)))
E=[];bad=0
for t in T:
    for a in range(2):
        try:
            e=yf.Ticker(t.replace(".","-")).get_earnings_dates(limit=60)
            if e is not None and len(e): e=e.copy(); e["t"]=t; E.append(e.reset_index()); break
        except Exception as x:
            if a: bad+=1; print("earn",t,str(x)[:80]) if bad<6 else None
            time.sleep(1)
    time.sleep(.25)
if E: pd.concat(E).to_csv("out/earnings.csv.gz",index=False)
print("earnings names",len(E),"bad",bad)
