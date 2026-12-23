"""Gold time-of-day with cheaper execution. Hours fixed from 2015-2022 (scripts/gold_hours.py):
short 16:00-16:59 ET, long 19:00-19:59 ET. One full-size GC contract ($100/point).

Execution variants:
  market : enter at the hour's first minute open, pay 0.1 slippage in and out
  limit  : rest a limit one tick (0.1) better than the hour's opening price; filled only if price trades
           THROUGH it (another 0.1) within the first 5 minutes, else no trade; exit at market with 0.1 slip
Fees: TopStep GC $4.32 round trip (0.0432 points)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "reports")
SPLIT = pd.Timestamp("2023-01-01")
FEE = 0.0432
TICK = 0.1


def run(lab, hour, d, mode):
    et = lab.et
    o, h, l, c = lab.mo, lab.mh, lab.ml, lab.mc
    starts = np.flatnonzero((et.hour == hour) & (et.minute == 0))
    rows = []
    for s in starts:
        day = et[s].normalize()
        # last minute of the same hour
        e = s
        while e + 1 < len(et) and et[e + 1].hour == hour and et[e + 1].normalize() == day:
            e += 1
        if e - s < 30:
            continue
        exit_px = c[e] - d * TICK
        if mode == "market":
            entry = o[s] + d * TICK
        else:
            lim = o[s] - d * TICK              # buy below / sell above the opening price
            filled = False
            for j in range(s, min(s + 5, e)):
                if (d == 1 and l[j] <= lim - TICK) or (d == -1 and h[j] >= lim + TICK):
                    filled = True; break
            if not filled:
                continue
            entry = lim
        pts = d * (exit_px - entry) - FEE
        rows.append((et[s], pts))
    return pd.DataFrame(rows, columns=["time", "pts"])


def main():
    lab = gold.Lab(gold.load_m1())
    res = []
    trades = {}
    for mode in ["market", "limit"]:
        parts = []
        for hour, d in [(16, -1), (19, 1)]:
            t = run(lab, hour, d, mode); t["leg"] = f"{hour}:00 {'short' if d < 0 else 'long'}"; parts.append(t)
        T = pd.concat(parts).sort_values("time")
        trades[mode] = T
        for leg, g in list(T.groupby("leg")) + [("both legs", T)]:
            for part, m in [("2015-2022", g.time < SPLIT), ("2023-2026", g.time >= SPLIT)]:
                x = g[m]["pts"]
                res.append(dict(execution=mode, leg=leg, period=part, trades=len(x), fill_rate=np.nan,
                                pts_per_trade=x.mean(), usd_per_trade_1GC=x.mean() * 100,
                                usd_per_year_1GC=x.sum() * 100 / (8 if part == "2015-2022" else 4),
                                t=x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 2 else np.nan))
    df = pd.DataFrame(res)
    df.to_csv(os.path.join(OUT, "gold_hours_exec.csv"), index=False)
    pd.set_option("display.width", 220)
    print(df.drop(columns="fill_rate").round(3).to_string(index=False))
    for mode, T in trades.items():
        by = T.groupby(T.time.dt.year)["pts"].sum() * 100
        print(f"\n{mode}: $ per year, 1 GC, both legs:\n", by.round(0).to_string())


if __name__ == "__main__":
    main()
