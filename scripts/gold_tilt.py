"""Does a fixed entry hour + direction + volatility-sized bracket beat the zero-edge win rate on gold?
One trade per day at hour H (ET), stop = k x 14-day average daily range, target = RR x stop, exit by
16:55 ET. Costs on an MGC basis (bot/gold.py). Pick on 2015-2022 by t-stat, test once on 2023-2026."""
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "reports")
SPLIT = pd.Timestamp("2023-01-01")


def main():
    m1 = gold.load_m1()
    lab = gold.Lab(m1)
    et = lab.et
    # daily range (session 18:00->17:00 ET), 14-day average, known before the day
    sess = (et - pd.Timedelta(hours=18)).normalize()
    rng = pd.Series(lab.mh, index=sess).groupby(level=0).max() - pd.Series(lab.ml, index=sess).groupby(level=0).min()
    atr = rng.rolling(14).mean().shift(1)
    # first minute of each ET hour, each calendar day
    df = pd.DataFrame({"et": et, "i": np.arange(len(et))})
    df["day"] = et.normalize(); df["hr"] = et.hour
    first = df[(et.minute == 0)].drop_duplicates(["day", "hr"])
    first = first[first["hr"] != 17]
    first["atr"] = atr.reindex((first["et"] - pd.Timedelta(hours=18)).dt.normalize()).to_numpy()
    first = first.dropna(subset=["atr"])
    ei = first["i"].to_numpy(np.int64)
    dl = np.searchsorted(lab.utc_ns, lab.cut_ns[ei]).astype(np.int64)
    ok = dl > ei
    first = first[ok]; ei = ei[ok]; dl = dl[ok]
    entry = lab.mo[ei]
    rows = []
    trades = {}
    for hr, d, k, rr in itertools.product(range(24), [1, -1], [0.25, 0.5, 1.0], [1.0, 2.0]):
        if hr == 17:
            continue
        m = first["hr"].to_numpy() == hr
        if m.sum() < 200:
            continue
        risk = k * first["atr"].to_numpy()[m]
        st = entry[m] - d * risk
        R, ex, oc = gold._simulate_all(lab.mo, lab.mh, lab.ml, lab.mc, ei[m], dl[m],
                                       np.full(m.sum(), d, np.int64), entry[m].astype(float), st.astype(float),
                                       float(rr), 0.0)
        t = first["et"].to_numpy()[m]
        tr = t < SPLIT.to_datetime64()
        key = (hr, d, k, rr)
        trades[key] = (t, R)
        def s(x):
            return dict(n=len(x), avgR=x.mean(), t=x.mean() / x.std(ddof=1) * np.sqrt(len(x)),
                        win=(x > 0).mean())
        a, b = s(R[tr]), s(R[~tr])
        rows.append(dict(hour=hr, dir="long" if d == 1 else "short", k=k, rr=rr,
                         **{f"tr_{x}": v for x, v in a.items()}, **{f"ho_{x}": v for x, v in b.items()},
                         zero_edge_win=1 / (1 + rr)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "gold_tilt.csv"), index=False)
    pd.set_option("display.width", 220)
    print(f"{len(df)} entry/exit rules tested")
    print("best 10 on 2015-2022:")
    top = df.sort_values("tr_t", ascending=False).head(10)
    print(top.round(3).to_string(index=False))
    n = len(df)
    print(f"\nnoise-only best t for {n} tries ~ {np.sqrt(2*np.log(n)):.2f}")
    print(f"share of the top 10 still positive on 2023-2026: {(top.ho_avgR > 0).mean():.1f}")
    print(f"average holdout avgR of top 10: {top.ho_avgR.mean():.3f}; of all rules: {df.ho_avgR.mean():.3f}")


if __name__ == "__main__":
    main()
