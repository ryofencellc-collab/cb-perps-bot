"""Fetch the full hourly history for every research market and save as gzip CSV in data/.
Runs in GitHub Actions (the dev sandbox can't reach Coinbase); results are committed so
research can run anywhere."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bot.data import DATA_DIR, fetch_candles  # noqa: E402

PRODUCTS = ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "LTC-USD", "BCH-USD", "AVAX-USD", "LINK-USD", "DOT-USD",
            "XLM-USD"]
# established meme coins listed on Coinbase (any that don't exist are skipped)
MEMES = ["DOGE-USD", "SHIB-USD", "PEPE-USD", "BONK-USD", "WIF-USD", "FLOKI-USD", "POPCAT-USD",
         "MOG-USD", "PENGU-USD", "TRUMP-USD", "FARTCOIN-USD", "MEW-USD", "PNUT-USD", "TURBO-USD"]
DAYS = 365 * 10

def update(p):
    """Incremental: only fetch candles after the last saved one (full history for new markets)."""
    import pandas as pd
    path = os.path.join(DATA_DIR, f"{p}_1h.csv.gz")
    old = pd.read_csv(path, index_col=0, parse_dates=True) if os.path.exists(path) else None
    if old is not None and len(old):
        days = (pd.Timestamp.now(tz="UTC") - old.index[-1]).days + 2
    else:
        days = DAYS
    df = fetch_candles(p, days)
    df = df[df.volume > 0] if len(df) else df
    if old is not None:
        df = pd.concat([old, df])
        df = df[~df.index.duplicated(keep="last")].sort_index()
    if df.empty:
        print(p, "no data")
        return
    df.to_csv(path)
    print(p, len(df), df.index.min(), df.index.max(), f"(fetched {days}d)")


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    for p in sys.argv[1:] or PRODUCTS + MEMES:
        try:
            update(p)
        except Exception as e:  # unknown product etc.
            print(p, "skipped:", str(e)[:120])
