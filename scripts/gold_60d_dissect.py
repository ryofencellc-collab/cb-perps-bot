"""Dissect the last 60 trading days of gold: swings, what came before them, and a reverse-engineered rule.
Then the honesty check: learn the same way on every earlier 60-day window and test on the next 60 days."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold  # noqa: E402

COST = 0.35
H = 4  # forward hours


def hourly(m):
    df = pd.DataFrame({"o": m.o.values, "h": m.h.values, "l": m.l.values, "c": m.c.values, "v": m.v.values},
                      index=pd.DatetimeIndex(m.et))
    b = df.resample("1h").agg({"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"}).dropna()
    return b


def features(b):
    f = pd.DataFrame(index=b.index)
    c = b.c
    tr = (b.h - b.l)
    atr = tr.rolling(24 * 5).mean()
    sess = (b.index - pd.Timedelta(hours=18)).normalize()
    dh = b.h.groupby(sess).max(); dl = b.l.groupby(sess).min()
    pdh = dh.shift(1).reindex(sess).values; pdl = dl.shift(1).reindex(sess).values
    adr = (dh - dl).rolling(20).mean().shift(1).reindex(sess).values
    f["hour"] = b.index.hour
    f["weekday"] = b.index.dayofweek
    f["move_1h"] = c.pct_change(1) * 100
    f["move_4h"] = c.pct_change(4) * 100
    f["move_24h"] = c.pct_change(23) * 100
    f["move_5d"] = c.pct_change(23 * 5) * 100
    f["volume_vs_avg"] = b.v / b.v.rolling(20).mean()
    f["range_today_vs_avg"] = (b.h.groupby(sess).cummax() - b.l.groupby(sess).cummin()) / adr
    hi20 = c.rolling(23 * 20).max(); lo20 = c.rolling(23 * 20).min()
    f["spot_in_20d_range"] = (c - lo20) / (hi20 - lo20)
    f["dist_ma20h_atr"] = (c - c.rolling(20).mean()) / atr
    f["dist_ma100h_atr"] = (c - c.rolling(100).mean()) / atr
    f["above_prev_day_high"] = (c > pdh).astype(float)
    f["below_prev_day_low"] = (c < pdl).astype(float)
    f["dist_round50"] = ((c + 25) % 50 - 25)
    d = c.diff(); up = d.clip(lower=0).rolling(14).mean(); dn = (-d.clip(upper=0)).rolling(14).mean()
    f["rsi14h"] = 100 - 100 / (1 + up / dn)
    f["vol24h_vs_vol5d"] = c.pct_change().rolling(24).std() / c.pct_change().rolling(24 * 5).std()
    f["bar_body_vs_range"] = (b.c - b.o) / tr.replace(0, np.nan)
    f["close_in_bar"] = (b.c - b.l) / tr.replace(0, np.nan)
    f["streak"] = np.sign(d).groupby((np.sign(d) != np.sign(d).shift()).cumsum()).cumcount() + 1
    f["streak"] *= np.sign(d)
    f["fwd"] = c.shift(-H) - c          # points, next 4 hours
    f["atr"] = atr
    return f


FEATS = ["hour", "weekday", "move_1h", "move_4h", "move_24h", "move_5d", "volume_vs_avg", "range_today_vs_avg",
         "spot_in_20d_range", "dist_ma20h_atr", "dist_ma100h_atr", "above_prev_day_high", "below_prev_day_low",
         "dist_round50", "rsi14h", "vol24h_vs_vol5d", "bar_body_vs_range", "close_in_bar", "streak"]


def learn(w):
    """Best feature/tercile: go long in the best tercile, short in the worst. Returns (feat, lo, hi, dir map, score)."""
    best = None
    for ft in FEATS:
        x = w[ft]
        if x.nunique() < 3:
            continue
        q = x.quantile([1 / 3, 2 / 3]).values
        t = np.digitize(x, q)
        means = [w.fwd[t == k].mean() for k in range(3)]
        hi, lo = int(np.argmax(means)), int(np.argmin(means))
        if hi == lo:
            continue
        sc = means[hi] - means[lo]
        if best is None or sc > best[-1]:
            best = (ft, q, hi, lo, sc)
    return best


def apply(rule, w):
    ft, q, hi, lo, _ = rule
    t = np.digitize(w[ft], q)
    d = np.where(t == hi, 1, np.where(t == lo, -1, 0))
    # one trade every 4 hours max (non-overlapping), so sample every 4th bar
    keep = np.arange(len(w)) % H == 0
    p = d * w.fwd.values - (d != 0) * COST
    return p[keep & (d != 0)]


def main():
    m = gold.load_m1()
    b = hourly(m)
    f = features(b).dropna()
    days = pd.DatetimeIndex(sorted(set(f.index.normalize())))
    last = f[f.index >= days[-60]]
    print(f"LAST 60 TRADING DAYS: {last.index[0]:%b %d} to {last.index[-1]:%b %d %Y}")
    c = b.c[b.index >= days[-60]]
    print(f"Start {c.iloc[0]:.0f}  end {c.iloc[-1]:.0f}  high {c.max():.0f} ({c.idxmax():%b %d})  low {c.min():.0f} ({c.idxmin():%b %d})")

    # 1. swings (zigzag 2%)
    piv = [(c.index[0], c.iloc[0])]; d = 0; ext = c.iloc[0]; exti = c.index[0]
    for t, p in c.items():
        if d >= 0 and p > ext or d <= 0 and p < ext:
            ext, exti = p, t
        if d >= 0 and p < ext * 0.98 and (d == 1 or ext > piv[-1][1]):
            piv.append((exti, ext)); d = -1; ext, exti = p, t
        elif d <= 0 and p > ext * 1.02 and (d == -1 or ext < piv[-1][1]):
            piv.append((exti, ext)); d = 1; ext, exti = p, t
    piv.append((exti, ext))
    print("\nSWINGS of 2%+ (start -> end):")
    for (t0, p0), (t1, p1) in zip(piv[:-1], piv[1:]):
        if t1 <= t0:
            continue
        pre = f.loc[:t0].iloc[-1]
        print(f"  {'UP  ' if p1 > p0 else 'DOWN'} {t0:%b %d %H:%M} -> {t1:%b %d %H:%M}  {p0:.0f}->{p1:.0f} "
              f"({(p1/p0-1)*100:+.1f}%, {(t1-t0).total_seconds()/3600:.0f}h) | before: 5d move {pre.move_5d:+.1f}%, "
              f"RSI {pre.rsi14h:.0f}, in 20d range {pre.spot_in_20d_range:.2f}, started {t0:%a} {t0.hour}:00")

    # 2. what came before big up vs big down 4-hour moves
    up = last[last.fwd >= last.fwd.quantile(0.8)]; dn = last[last.fwd <= last.fwd.quantile(0.2)]
    rows = []
    for ft in FEATS:
        rc = last[ft].corr(last.fwd, method="spearman")
        rows.append(dict(variable=ft, before_big_UP=round(up[ft].median(), 2), before_big_DOWN=round(dn[ft].median(), 2),
                         typical=round(last[ft].median(), 2), link_to_next_4h=round(rc, 3)))
    R = pd.DataFrame(rows).sort_values("link_to_next_4h", key=abs, ascending=False)
    print(f"\nBEFORE THE BIGGEST 20% UP vs DOWN 4-HOUR MOVES (last 60 days, {len(last)} hours):")
    print(R.to_string(index=False))
    hrs = last.groupby("hour").fwd.mean().round(1)
    print("\nAverage next-4h move by hour of day (points):", hrs.to_dict())
    print("By weekday:", last.groupby("weekday").fwd.mean().round(1).to_dict())

    # 3. reverse-engineer from last 60 days
    rule = learn(last)
    p = apply(rule, last)
    print(f"\nREVERSE-ENGINEERED RULE from these 60 days: variable '{rule[0]}', cut points {np.round(rule[1], 2)}, "
          f"long tercile {rule[2]}, short tercile {rule[3]}")
    print(f"  On the same 60 days (in-sample): {len(p)} trades, {p.mean():+.2f} pts/trade, ${10*p.sum():+.0f} per MGC")

    # 4. honesty check: learn on each 60-day window, trade the next 60 days
    out = []
    for k in range(60, len(days) - 60, 60):
        tr = f[(f.index >= days[k - 60]) & (f.index < days[k])]
        te = f[(f.index >= days[k]) & (f.index < days[k + 60])]
        rl = learn(tr)
        ins = apply(rl, tr); oos = apply(rl, te)
        out.append(dict(learned_to=days[k].date(), var=rl[0], in_sample=ins.mean(), next_60d=oos.mean(), n=len(oos)))
    O = pd.DataFrame(out)
    print(f"\nLEARN-60-DAYS-THEN-TRADE-THE-NEXT-60, repeated {len(O)} times since 2015:")
    print(f"  in-sample avg {O.in_sample.mean():+.2f} pts/trade; next 60 days avg {O.next_60d.mean():+.2f} pts/trade; "
          f"next-60 windows positive {(O.next_60d > 0).sum()}/{len(O)}")
    print("  last 6 windows:"); print(O.tail(6).round(2).to_string(index=False))
    print("  variables picked most often:", O["var"].value_counts().head(6).to_dict())
    R.to_csv(os.path.join(os.path.dirname(__file__), "..", "reports", "gold_60d_variables.csv"), index=False)
    O.to_csv(os.path.join(os.path.dirname(__file__), "..", "reports", "gold_60d_walkforward.csv"), index=False)


if __name__ == "__main__":
    main()
