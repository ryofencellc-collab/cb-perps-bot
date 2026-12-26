"""Recent gold futures bars from Yahoo (runs on GitHub Actions): MGC=F and GC=F, 5-minute (60 days), 1-minute (7 days)."""
import os
import yfinance as yf

OUT = os.path.join(os.path.dirname(__file__), "..", "fut")
os.makedirs(OUT, exist_ok=True)
for sym in ("MGC=F", "GC=F"):
    for interval, period in (("5m", "60d"), ("1m", "7d")):
        d = yf.download(sym, interval=interval, period=period, progress=False, auto_adjust=False, prepost=True)
        if d is None or d.empty:
            print("empty", sym, interval); continue
        if hasattr(d.columns, "levels"):
            d.columns = [c[0] for c in d.columns]
        d.index.name = "time"
        name = sym.replace("=F", "")
        d.to_csv(os.path.join(OUT, f"{name}_{interval}.csv"))
        print(sym, interval, len(d), d.index[0], d.index[-1])
