"""Fetch non-price data (runs on GitHub Actions; this workspace cannot reach these sites).
FRED series via fredgraph.csv (no key), Shiller CAPE (Yale), BitMEX XBTUSD funding history, Fear & Greed."""
import io
import json
import os
import time
import urllib.request

import pandas as pd

OUT = os.path.join(os.path.dirname(__file__), "..", "data", "macro")
os.makedirs(OUT, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (research script; github actions)"}
FRED = ["T10Y2Y", "T10Y3M", "BAA10Y", "AAA10Y", "DGS10", "DGS2", "DFF", "NFCI", "ANFCI", "STLFSI4", "ICSA",
        "SAHMREALTIME", "UNRATE", "T5YIE", "DTWEXBGS", "VIXCLS", "WALCL", "M2SL", "UMCSENT"]


def get(url, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            print("retry", url, e)
            time.sleep(5 * (i + 1))
    return None


def main():
    status = {}
    for s in FRED:
        b = get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}")
        if b:
            open(os.path.join(OUT, f"fred_{s}.csv"), "wb").write(b); status[s] = len(b)
        time.sleep(1)
    b = get("http://www.econ.yale.edu/~shiller/data/ie_data.xls")
    if b:
        open(os.path.join(OUT, "shiller_ie_data.xls"), "wb").write(b); status["shiller"] = len(b)
    # BitMEX funding (8-hourly, since 2016), paged
    rows, start = [], 0
    while True:
        b = get(f"https://www.bitmex.com/api/v1/funding?symbol=XBTUSD&count=500&start={start}&reverse=false")
        if not b:
            break
        page = json.loads(b)
        if not page:
            break
        rows += page; start += len(page)
        if len(page) < 500:
            break
        time.sleep(1.2)
    if rows:
        pd.DataFrame(rows)[["timestamp", "fundingRate"]].to_csv(os.path.join(OUT, "bitmex_funding.csv"), index=False)
        status["bitmex_funding"] = len(rows)
    if not rows:   # BitMEX blocked: Deribit BTC-PERPETUAL hourly funding, paged by 30 days
        import datetime as dt
        t = int(dt.datetime(2018, 9, 1).timestamp() * 1000); end = int(time.time() * 1000)
        out = []
        while t < end:
            b = get("https://www.deribit.com/api/v2/public/get_funding_rate_history?instrument_name=BTC-PERPETUAL"
                    f"&start_timestamp={t}&end_timestamp={min(t + 30*86400000, end)}")
            if not b:
                break
            out += json.loads(b).get("result", []); t += 30 * 86400000; time.sleep(0.3)
        if out:
            pd.DataFrame(out)[["timestamp", "interest_8h"]].to_csv(os.path.join(OUT, "deribit_funding.csv"), index=False)
            status["deribit_funding"] = len(out)
    b = get("https://api.alternative.me/fng/?limit=0&format=json")
    if b:
        d = json.loads(b)["data"]
        pd.DataFrame(d)[["timestamp", "value"]].to_csv(os.path.join(OUT, "fear_greed.csv"), index=False)
        status["fear_greed"] = len(d)
    json.dump(status, open(os.path.join(OUT, "status.json"), "w"), indent=1)
    print(status)


if __name__ == "__main__":
    main()
