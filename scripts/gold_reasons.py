"""Run the three pre-registered gold ideas (reports/gold_reasons_prereg.md) once each."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold  # noqa: E402

COST = 0.35  # points per round trip


def price_at(idx_ns, opens, when):
    """Open of the first minute at/after `when` (within 5 min), else nan."""
    w = pd.DatetimeIndex(when).as_unit("ns").asi8
    i = np.searchsorted(idx_ns, w)
    ok = i < len(idx_ns)
    out = np.full(len(w), np.nan)
    j = np.where(ok, i, 0)
    good = ok & (idx_ns[j] - w <= 5 * 60e9)
    out[good] = opens[j[good]]
    return out


def summarize(name, dates, pnl, rows):
    s = pd.Series(pnl, index=pd.DatetimeIndex(dates)).dropna()
    if not len(s):
        return
    y = s.groupby(s.index.year).sum()
    tr = s[s.index.year <= 2022]; ho = s[s.index.year >= 2023]
    rows.append(dict(idea=name, trades=len(s), win=round((s > 0).mean(), 3),
                     pts_per_trade=round(s.mean(), 2), train_2015_22=round(tr.mean(), 2),
                     hold_2023_26=round(ho.mean(), 2), y2025=round(y.get(2025, np.nan), 1),
                     y2026=round(y.get(2026, np.nan), 1), pos_years=f"{(y > 0).sum()}/{len(y)}",
                     usd_2026_1MGC=round(10 * y.get(2026, np.nan))))


def main():
    m = gold.load_m1()
    utc = pd.DatetimeIndex(m["utc"]).as_unit("ns")
    o = m["o"].to_numpy(); c = m["c"].to_numpy()
    et = pd.DatetimeIndex(m["et"]).as_unit("ns")
    lon = utc.tz_convert("Europe/London").tz_localize(None).as_unit("ns")
    et_ns = et.asi8; lon_ns = lon.asi8
    # 14-day average daily range (sessions 18:00 ET), known before the day
    sk = (et - pd.Timedelta(hours=18)).normalize()
    dr = pd.DataFrame({"h": m["h"].to_numpy(), "l": m["l"].to_numpy()}, index=sk).groupby(level=0).agg({"h": "max", "l": "min"})
    adr = (dr.h - dr.l).rolling(14).mean().shift(1)
    rows = []

    days = pd.DatetimeIndex(sorted(set(lon.normalize()))); days = days[days.dayofweek < 5]

    # 1. London fix fade
    for nm, a, b, x in (("1 PM fix fade", "14:00", "15:00", "16:00"), ("1 AM fix fade", "09:30", "10:30", "11:30")):
        pa = price_at(lon_ns, o, days + pd.Timedelta(a + ":00")); pb = price_at(lon_ns, o, days + pd.Timedelta(b + ":00"))
        px = price_at(lon_ns, o, days + pd.Timedelta(x + ":00"))
        d = -np.sign(pb - pa)
        pnl = np.where(d != 0, d * (px - pb) - COST, np.nan)
        summarize(nm, days, pnl, rows)
        summarize(nm + " (reverse: follow)", days, np.where(d != 0, -d * (px - pb) - COST, np.nan), rows)

    # 2. News follow-through
    edays = pd.DatetimeIndex(sorted(set(et.normalize()))); edays = edays[edays.dayofweek < 5]
    A = adr.reindex(edays - pd.Timedelta(days=1)).to_numpy()   # session that started 18:00 the evening before
    for nm, a, b, x in (("2 8:30 news follow", "08:30", "08:45", "11:30"), ("2 14:00 Fed-time follow", "14:00", "14:15", "16:00")):
        pa = price_at(et_ns, o, edays + pd.Timedelta(a + ":00")); pb = price_at(et_ns, o, edays + pd.Timedelta(b + ":00"))
        px = price_at(et_ns, o, edays + pd.Timedelta(x + ":00"))
        mv = pb - pa; big = np.abs(mv) >= 0.2 * A
        d = np.sign(mv)
        pnl = np.where(big & (d != 0), d * (px - pb) - COST, np.nan)
        summarize(nm, edays, pnl, rows)
        summarize(nm + " (reverse: fade)", edays, np.where(big & (d != 0), -d * (px - pb) - COST, np.nan), rows)
        if a == "08:30":
            ff = (edays.dayofweek == 4) & (edays.day <= 7)
            summarize(nm + " first Fridays", edays, np.where(ff & big & (d != 0), d * (px - pb) - COST, np.nan), rows)

    # 3. Slow trend on 17:00 ET closes
    close17 = pd.Series(price_at(et_ns, o, edays + pd.Timedelta("17:00:00")) if False else
                        price_at(et_ns, c, edays + pd.Timedelta("16:59:00")), index=edays).dropna()
    ret = close17.diff()
    hold = ret.copy() * np.nan
    bh = ret.copy()
    summarize("3 buy-and-hold (benchmark, daily)", bh.index, bh.to_numpy(), rows)
    for L in (60, 20, 120):
        sig = np.sign(close17 - close17.shift(L)).shift(1)   # decided at yesterday's close
        flips = sig.diff().abs().fillna(0) / 2
        pnl = sig * ret - flips * COST
        summarize(f"3 trend {L}d long/short (daily)", pnl.index, pnl.to_numpy(), rows)
        lf = sig.clip(lower=0); pnl2 = lf * ret - lf.diff().abs().fillna(0) * COST
        summarize(f"3 trend {L}d long-or-flat (daily)", pnl2.index, pnl2.to_numpy(), rows)
        short = (-sig.clip(upper=0)); pnl3 = -short * ret - short.diff().abs().fillna(0) * COST
        summarize(f"3 trend {L}d shorts only (daily)", pnl3.index, pnl3.to_numpy(), rows)

    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(os.path.dirname(__file__), "..", "reports", "gold_reasons.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R.to_string(index=False))


if __name__ == "__main__":
    main()
