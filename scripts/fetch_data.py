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

if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    for p in sys.argv[1:] or PRODUCTS + MEMES:
        try:
            df = fetch_candles(p, DAYS)
        except Exception as e:  # unknown product etc.
            print(p, "skipped:", str(e)[:120])
            continue
        if df.empty:
            print(p, "no data")
            continue
        df = df[df.volume > 0] if len(df) else df
        df.to_csv(os.path.join(DATA_DIR, f"{p}_1h.csv.gz"))
        print(p, len(df), df.index.min(), df.index.max())
