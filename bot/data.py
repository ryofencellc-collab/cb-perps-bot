"""Download and cache hourly candles from Coinbase Exchange's public API (no key needed)."""
import os
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

BASE = "https://api.exchange.coinbase.com"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def fetch_candles(product: str, days: int, granularity: int = 3600) -> pd.DataFrame:
    end = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(days=days)
    step = timedelta(seconds=granularity * 300)  # API max 300 candles per call
    rows, cur = [], start
    while cur < end:
        nxt = min(cur + step, end)
        for attempt in range(5):
            r = requests.get(
                f"{BASE}/products/{product}/candles",
                params={"granularity": granularity, "start": cur.isoformat(), "end": nxt.isoformat()},
                timeout=20,
            )
            if r.status_code == 429:
                time.sleep(1 + attempt)
                continue
            r.raise_for_status()
            rows.extend(r.json())
            break
        cur = nxt
        time.sleep(0.15)
    df = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"])
    df = df.drop_duplicates("time").sort_values("time")
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    return df.set_index("time")[["open", "high", "low", "close", "volume"]].astype(float)


def load(product: str, days: int, refresh: bool = False) -> pd.DataFrame:
    os.makedirs(DATA_DIR, exist_ok=True)
    gz = os.path.join(DATA_DIR, f"{product}_1h.csv.gz")
    if os.path.exists(gz) and not refresh:
        df = pd.read_csv(gz, index_col=0, parse_dates=True)
        return df[df.index >= df.index[-1] - pd.Timedelta(days=days)]
    path = os.path.join(DATA_DIR, f"{product}_1h.csv")
    if os.path.exists(path) and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    df = fetch_candles(product, days)
    df.to_csv(path)
    return df


def recent(product: str, bars: int = 400) -> pd.DataFrame:
    return fetch_candles(product, days=bars // 24 + 2).iloc[-bars:]


def floor_daily_index(df: pd.DataFrame) -> pd.DataFrame:
    df.index = df.index.floor("1D")
    return df
