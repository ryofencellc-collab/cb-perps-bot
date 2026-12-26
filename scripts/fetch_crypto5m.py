"""Download 5-minute Coinbase candles per year (runs on GitHub Actions). Usage: fetch_crypto5m.py BTC-USD 2017"""
import os
import sys
import time
from datetime import datetime, timezone, timedelta

import pandas as pd
import requests

BASE = "https://api.exchange.coinbase.com"
OUT = os.path.join(os.path.dirname(__file__), "..", "c5m")


def year(product, y):
    start = datetime(y, 1, 1, tzinfo=timezone.utc)
    end = min(datetime(y + 1, 1, 1, tzinfo=timezone.utc), datetime.now(timezone.utc))
    step = timedelta(seconds=300 * 300)
    rows, cur = [], start
    while cur < end:
        nxt = min(cur + step, end)
        for attempt in range(8):
            try:
                r = requests.get(f"{BASE}/products/{product}/candles",
                                 params={"granularity": 300, "start": cur.isoformat(), "end": nxt.isoformat()}, timeout=30)
                if r.status_code == 429:
                    time.sleep(1 + attempt); continue
                r.raise_for_status(); rows.extend(r.json()); break
            except Exception as e:  # noqa: BLE001
                print("retry", cur, e); time.sleep(2 + attempt)
        cur = nxt
        time.sleep(0.12)
    df = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"]).drop_duplicates("time").sort_values("time")
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, f"{product}_5m_{y}.csv.gz"), index=False, compression="gzip")
    print(product, y, len(df))


if __name__ == "__main__":
    year(sys.argv[1], int(sys.argv[2]))
