"""Popular gold-trader setups, coded as described, tested on 2015-2026 spot gold (1-minute exits, MGC costs).

1 ARB    Asian range breakout: range 19:00-02:59 ET; first 15-min close beyond it 03:00-07:59 ET.
         Stop: opposite side of the range, or range middle. Target 1R or 2R. Out by 16:55 ET.
2 JUDAS  Asian sweep reversal: 15-min bar 02:00-04:59 ET trades beyond the Asian high (low) and closes back
         inside -> short (long). Stop beyond the sweep bar's extreme. Target opposite Asian side, 1R or 2R.
3 NYORB  New York opening range from 08:20 ET (15 / 30 / 60 min); first 5-min close beyond it before 11:00.
         Stop opposite side. Target 1R or 2R.
4 8PM    Range = 20:00-20:04 ET 5-min bar; first 5-min close beyond it until 21:40. Stop opposite side.
         Target 1R / 2R. Also Sun-Wed only (as the script's default days).
5 SB     Silver Bullet: 10:00-10:59 ET, price takes out the 08:20-09:59 high (low), then a bearish (bullish)
         5-min fair value gap forms -> enter at its close; stop beyond the sweep extreme. Target 1R / 2R.
6 PDSW   Prior-session high/low sweep: 15-min bar 08:20-10:59 trades beyond the prior session's high (low)
         and closes back inside -> fade. Stop beyond the bar's extreme. Target 1R / 2R.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "reports")


def main():
    lab = gold.Lab(gold.load_m1())
    mo, mh, ml, mc = lab.mo, lab.mh, lab.ml, lab.mc
    B5, B15 = lab.bars(5), lab.bars(15)

    def frame(B):
        t = pd.DatetimeIndex(B["t"])
        return pd.DataFrame({"t": t, "o": B["o"], "h": B["h"], "l": B["l"], "c": B["c"], "e": B["e"],
                             "date": t.normalize(), "hm": t.hour * 60 + t.minute, "dow": t.dayofweek})
    F5, F15 = frame(B5), frame(B15)
    # prior session (18:00-17:00) high/low
    sk = (lab.et - pd.Timedelta(hours=18)).normalize()
    shi = pd.Series(mh, index=sk).groupby(level=0).max(); slo = pd.Series(ml, index=sk).groupby(level=0).min()

    trades = []

    def add(name, ei, d, entry, stop, rr, t, tgt_price=None):
        if ei >= len(mo):
            return
        risk = abs(entry - stop)
        if risk < 0.3 or (d == 1 and stop >= entry) or (d == -1 and stop <= entry):
            return
        dl = int(np.searchsorted(lab.utc_ns, lab.cut_ns[ei]))
        if dl <= ei:
            return
        r_ = (abs(tgt_price - entry) / risk) if tgt_price is not None else rr
        if r_ <= 0.2:
            return
        R, ex, oc = gold._simulate(mo, mh, ml, mc, int(ei), dl, int(d), float(entry), float(stop), float(r_), 0.0)
        trades.append(dict(setup=name, time=t, dir=d, R=R, risk=risk, rr=r_))

    g15 = dict(tuple(F15.groupby("date")))
    g5 = dict(tuple(F5.groupby("date")))
    dates = sorted(g15)
    for i, day in enumerate(dates):
        d15 = g15[day]; d5 = g5.get(day)
        prev = dates[i - 1] if i else None
        # Asian range: 19:00-23:59 of the previous calendar day + 00:00-02:59 today
        if prev is None or (day - prev).days > 3:
            continue
        p15 = g15[prev]
        asia = pd.concat([p15[p15.hm >= 19 * 60], d15[d15.hm < 3 * 60]])
        if len(asia) >= 20:
            ah, al = asia.h.max(), asia.l.min(); mid = (ah + al) / 2
            # 1 ARB
            w = d15[(d15.hm >= 180) & (d15.hm < 480)]
            br = w[(w.c > ah) | (w.c < al)]
            if len(br):
                b = br.iloc[0]; d = 1 if b.c > ah else -1
                for sname, st in (("opposite", al if d == 1 else ah), ("middle", mid)):
                    for rr in (1.0, 2.0):
                        add(f"ARB stop={sname} {rr:g}R", b.e, d, b.c, st, rr, b.t)
            # 2 JUDAS
            w = d15[(d15.hm >= 120) & (d15.hm < 300)]
            sw = w[((w.h > ah) & (w.c < ah) & (w.c > al)) | ((w.l < al) & (w.c > al) & (w.c < ah))]
            if len(sw):
                b = sw.iloc[0]; d = -1 if b.h > ah else 1
                st = b.h + 0.1 if d == -1 else b.l - 0.1
                add("JUDAS target=opposite side", b.e, d, b.c, st, 0, b.t, tgt_price=al if d == -1 else ah)
                for rr in (1.0, 2.0):
                    add(f"JUDAS {rr:g}R", b.e, d, b.c, st, rr, b.t)
        if d5 is not None:
            # 3 NYORB
            for L in (15, 30, 60):
                rng = d5[(d5.hm >= 500) & (d5.hm < 500 + L)]
                if len(rng) >= L // 5:
                    oh, ol = rng.h.max(), rng.l.min()
                    w = d5[(d5.hm >= 500 + L) & (d5.hm < 660)]
                    br = w[(w.c > oh) | (w.c < ol)]
                    if len(br):
                        b = br.iloc[0]; d = 1 if b.c > oh else -1
                        for rr in (1.0, 2.0):
                            add(f"NYORB {L}m {rr:g}R", b.e, d, b.c, ol if d == 1 else oh, rr, b.t)
            # 4 8PM (evening of this calendar day)
            r8 = d5[d5.hm == 1200]
            if len(r8):
                rh, rl = r8.h.iloc[0], r8.l.iloc[0]
                w = d5[(d5.hm >= 1205) & (d5.hm <= 1300)]
                br = w[(w.c > rh) | (w.c < rl)]
                if len(br):
                    b = br.iloc[0]; d = 1 if b.c > rh else -1
                    for rr in (1.0, 2.0):
                        add(f"8PM {rr:g}R", b.e, d, b.c, rl - 0.1 if d == 1 else rh + 0.1, rr, b.t)
                        if b.dow in (6, 0, 1, 2):
                            add(f"8PM Sun-Wed {rr:g}R", b.e, d, b.c, rl - 0.1 if d == 1 else rh + 0.1, rr, b.t)
            # 5 Silver Bullet
            pre = d5[(d5.hm >= 500) & (d5.hm < 600)]
            w = d5[(d5.hm >= 600) & (d5.hm < 660)].reset_index(drop=True)
            if len(pre) >= 15 and len(w) >= 3:
                ph, pl = pre.h.max(), pre.l.min()
                swept_hi = swept_lo = None
                for k in range(len(w)):
                    if swept_hi is None and w.h[k] > ph:
                        swept_hi = w.h[:k + 1].max()
                    if swept_lo is None and w.l[k] < pl:
                        swept_lo = w.l[:k + 1].min()
                    if k >= 2:
                        if swept_hi is not None and w.h[k] < w.l[k - 2]:      # bearish FVG after high sweep
                            for rr in (1.0, 2.0):
                                add(f"SILVER BULLET {rr:g}R", w.e[k], -1, w.c[k], max(swept_hi, w.h[:k + 1].max()) + 0.1, rr, w.t[k])
                            break
                        if swept_lo is not None and w.l[k] > w.h[k - 2]:      # bullish FVG after low sweep
                            for rr in (1.0, 2.0):
                                add(f"SILVER BULLET {rr:g}R", w.e[k], 1, w.c[k], min(swept_lo, w.l[:k + 1].min()) - 0.1, rr, w.t[k])
                            break
        # 6 prior-session high/low sweep
        ps = shi.index.searchsorted(day - pd.Timedelta(days=1)) - 1   # session before the one now trading
        if ps >= 0:
            ph, pl = shi.iloc[ps], slo.iloc[ps]
            w = d15[(d15.hm >= 500) & (d15.hm < 660)]
            sw = w[((w.h > ph) & (w.c < ph)) | ((w.l < pl) & (w.c > pl))]
            if len(sw):
                b = sw.iloc[0]; d = -1 if b.h > ph else 1
                st = b.h + 0.1 if d == -1 else b.l - 0.1
                for rr in (1.0, 2.0):
                    add(f"PRIOR-DAY SWEEP {rr:g}R", b.e, d, b.c, st, rr, b.t)
    T = pd.DataFrame(trades)
    T.to_csv(os.path.join(OUT, "gold_trader_setups_trades.csv.gz"), index=False, compression="gzip")
    tr = T.time < "2023-01-01"
    rows = []
    for s, g in T.groupby("setup"):
        t = g.time < "2023-01-01"
        by = g.groupby(g.time.dt.year).R.sum()
        rows.append(dict(setup=s, trades=len(g), per_year=round(len(g) / 12), longs=round((g.dir == 1).mean(), 2),
                         win=round((g.R > 0).mean(), 3), avgR_2015_2022=g.R[t].mean(), avgR_2023_2026=g.R[~t].mean(),
                         avgR_all=g.R.mean(), positive_years=f"{(by > 0).sum()}/{len(by)}"))
    S = pd.DataFrame(rows).sort_values("avgR_all", ascending=False)
    S.to_csv(os.path.join(OUT, "gold_trader_setups.csv"), index=False)
    pd.set_option("display.width", 220)
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
