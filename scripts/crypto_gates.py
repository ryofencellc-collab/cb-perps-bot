"""Out-of-market test: the frozen gold gate families applied to BTC and ETH, nothing re-optimized.

Data: Coinbase 5-minute candles (crypto-5m branch). Same IFVG rules, ET session starts and 16:55 ET exit.
Costs: Coinbase US perps 0.10% fee + 0.03% slippage per side (bot/config.py). The engine's gold point costs
are removed and replaced by these percentage costs.
Gold gates used training-tercile cutoffs, so each is transferred as the crypto training (2017-2022) tercile:
  A (body stop): entry hour >= 16.2 ET, stop size (% of price) in its top third, stop vs 14-day range in its top third
  B (wick stop): 14-day range (% of price) in its top third, inversion volume ratio in its top third,
                 last-hour move with the trade in its top third
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold  # noqa: E402
from scripts.gold_gates2 import build  # noqa: E402
from scripts.direction_macro import fred  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "reports")
SIDE_COST = 0.0013


def load5m(sym):
    files = sorted(glob.glob(os.path.join(ROOT, "c5m", f"{sym}-USD_5m_*.csv.gz")))
    d = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates("time").sort_values("time")
    ts = pd.to_datetime(d["time"], unit="s", utc=True)
    m = pd.DataFrame({"o": d["open"].to_numpy(float), "h": d["high"].to_numpy(float), "l": d["low"].to_numpy(float),
                      "c": d["close"].to_numpy(float), "v": d["volume"].to_numpy(float)})
    m["utc"] = ts.dt.tz_localize(None).to_numpy() if False else ts.to_numpy()
    m["et"] = ts.dt.tz_convert(gold.ET).dt.tz_localize(None).to_numpy()
    return m.reset_index(drop=True)


def main():
    didx = pd.date_range("2016-01-01", "2026-12-31")
    dollar = fred("DTWEXBGS", didx); ry = fred("DGS10", didx) - fred("T5YIE", didx); vix = fred("VIXCLS", didx)
    macro = {"dollar_change_1m_with": np.log(dollar / dollar.shift(30)), "real_yield_change_1m_with": ry - ry.shift(30),
             "vix": vix, "vix_change_1w": np.log(vix / vix.shift(7))}
    rows, trades = [], []
    for sym in ("BTC", "ETH"):
        m = load5m(sym)
        lab = gold.Lab(m)
        et = lab.et
        skey = (et - pd.Timedelta(hours=18)).normalize()
        hi = pd.Series(lab.mh, index=skey).groupby(level=0).max(); lo = pd.Series(lab.ml, index=skey).groupby(level=0).min()
        atr = (hi - lo).rolling(14).mean().shift(1)
        for stop, fam in ((0, "A"), (1, "B")):
            F = build(lab, 15, stop, atr, hi.shift(1), lo.shift(1), macro, step=5)
            # swap gold point costs for crypto percentage costs
            gold_cost = (gold.ENTRY_SLIP + gold.COMMISSION + gold.STOP_SLIP * np.isin(F.outcome, (-1, 2))) / F.risk
            F["R"] = F.R + gold_cost - 2 * SIDE_COST * F.entry / F.risk
            tr = np.asarray(pd.DatetimeIndex(F.time) < "2023-01-01")
            q = lambda col: np.nanquantile(F[col].to_numpy(float)[tr], 2 / 3)
            if fam == "A":
                g = (F.hour >= 16.2) & (F.risk_bps >= q("risk_bps")) & (F.risk_atr >= q("risk_atr"))
            else:
                g = (F.atr_bps >= q("atr_bps")) & (F.inv_volume_ratio >= q("inv_volume_ratio")) & (F.r1h_with >= q("r1h_with"))
            g = g.to_numpy()
            for label, mask in (("all setups", np.ones(len(F), bool)), (f"gate {fam}", g)):
                x = F[mask]; t = tr[mask]
                by = x.groupby(x.time.dt.year).R.sum()
                rows.append(dict(coin=sym, family=fam, set=label, trades=len(x), longs=(x.dir == 1).mean(),
                                 win=(x.R > 0).mean(), avgR_2017_2022=x.R[t].mean(), avgR_2023_2026=x.R[~t].mean(),
                                 avgR_all=x.R.mean(), positive_years=f"{(by > 0).sum()}/{len(by)}",
                                 median_stop_pct=float(np.median(x.risk / x.entry * 100))))
            gx = F[g].assign(coin=sym, family=fam); trades.append(gx)
            print(sym, fam, "by year:", F[g].groupby(F[g].time.dt.year).R.sum().round(1).to_dict(), flush=True)
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "crypto_gates.csv"), index=False)
    pd.concat(trades).to_csv(os.path.join(OUT, "crypto_gates_trades.csv.gz"), index=False, compression="gzip")
    pd.set_option("display.width", 220)
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
