"""Daily OHLC for SPY/QQQ (+ VIX) since inception. Tries Yahoo (yfinance), falls back to Stooq."""
import io
import os
import sys

import pandas as pd
import requests

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
TICKERS = {"SPY": "spy.us", "QQQ": "qqq.us", "IWM": "iwm.us", "^VIX": None, "^VIX1D": None, "^VIX9D": None,
           "^VIX3M": None, "SVXY": "svxy.us", "VIXY": "vixy.us", "TLT": "tlt.us", "GLD": "gld.us", "IEF": "ief.us",
           "XLK": "xlk.us", "XLF": "xlf.us", "XLE": "xle.us", "XLV": "xlv.us", "XLI": "xli.us", "XLY": "xly.us",
           "XLP": "xlp.us", "XLU": "xlu.us", "XLB": "xlb.us", "BIL": "bil.us"}


def yahoo(t):
    import yfinance as yf
    df = yf.download(t, start="1993-01-01", auto_adjust=False, progress=False, multi_level_index=False)
    if df is None or df.empty:
        raise RuntimeError("empty")
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "adj close", "volume"]]
    df.columns = ["open", "high", "low", "close", "adj_close", "volume"]
    return df


def stooq(sym):
    r = requests.get(f"https://stooq.com/q/d/l/?s={sym}&i=d", timeout=30)
    df = pd.read_csv(io.StringIO(r.text), parse_dates=["Date"], index_col="Date").rename(columns=str.lower)
    df["adj_close"] = df["close"]
    return df


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for t, s in TICKERS.items():
        try:
            df, src = yahoo(t), "yahoo"
        except Exception as e:
            if not s:
                print(t, "failed", e)
                continue
            df, src = stooq(s), "stooq"
        name = t.replace("^", "")
        df.index.name = "date"
        df.to_csv(os.path.join(OUT, f"{name}_1d.csv.gz"))
        print(t, src, len(df), df.index.min(), df.index.max())
    sys.exit(0)
