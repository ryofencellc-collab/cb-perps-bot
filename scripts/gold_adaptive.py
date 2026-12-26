"""Adaptive gates on gold: short memory, re-picked constantly (Dillon's idea).

Each month M (2016-2026): look only at the last L months of gold IFVG setups (15-min, all five sessions,
body or wick stop, 1:1, MGC costs). Cutoffs (terciles) come from that window only. Search all pair and triple
gates (both sides: 30-70% longs, minimum trades scaled to the window), pick the top K by t-stat, trade them
in month M (each setup once). Variants:
  reselect : re-pick every month
  ride     : keep the same gates (cutoffs refreshed monthly) until they lose money in a month, then re-pick
Lookbacks L = 3, 6, 12 months; K = 1, 5, 10.
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold  # noqa: E402
from scripts.gold_gates2 import build, search  # noqa: E402
from scripts.direction_macro import fred  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "reports")
FEATS_SKIP = ("R", "dir", "time", "risk", "entry", "outcome", "exit_time")


def make_conditions(F, win):
    feats = [c for c in F.columns if c not in FEATS_SKIP]
    conds, var = [], []
    for vi, col in enumerate(feats):
        x = F[col]
        if col in ("session", "dow", "with_trend"):
            for v in sorted(F[col].unique()):
                conds.append((x == v).to_numpy()); var.append(vi)
        else:
            x = x.to_numpy(float)
            xw = x[win]; xw = xw[~np.isnan(xw)]
            q1, q2 = (np.quantile(xw, [1 / 3, 2 / 3]) if len(xw) > 10 else (np.nan, np.nan))
            conds += [x <= q1, (x > q1) & (x < q2), x >= q2]; var += [vi] * 3
    return np.array(conds, dtype=np.bool_), np.array(var, np.int64)


def top_gates(C, var, R, win, lng, nmin, K):
    N, T, L, HM, HN, TRM = search(C, var, R, win, lng, nmin)
    ii, jj, kk = np.nonzero(N >= nmin)
    ok = (jj > ii) & (kk >= jj) & (var[ii] != var[jj]) & ((kk == jj) | ((var[kk] != var[ii]) & (var[kk] != var[jj])))
    ok &= (L[ii, jj, kk] >= 0.3) & (L[ii, jj, kk] <= 0.7) & (T[ii, jj, kk] > 0)
    ii, jj, kk = ii[ok], jj[ok], kk[ok]
    o = np.argsort(-T[ii, jj, kk])[:K]
    return [(ii[q], jj[q], kk[q]) for q in o]


def main():
    lab = gold.Lab(gold.load_m1()); et = lab.et
    skey = (et - pd.Timedelta(hours=18)).normalize()
    hi = pd.Series(lab.mh, index=skey).groupby(level=0).max(); lo = pd.Series(lab.ml, index=skey).groupby(level=0).min()
    atr = (hi - lo).rolling(14).mean().shift(1)
    didx = pd.date_range("2014-01-01", "2026-12-31")
    dollar = fred("DTWEXBGS", didx); ry = fred("DGS10", didx) - fred("T5YIE", didx); vix = fred("VIXCLS", didx)
    macro = {"dollar_change_1m_with": np.log(dollar / dollar.shift(30)), "real_yield_change_1m_with": ry - ry.shift(30),
             "vix": vix, "vix_change_1w": np.log(vix / vix.shift(7))}
    rows = []
    for st in (0, 1):
        F = build(lab, 15, st, atr, hi.shift(1), lo.shift(1), macro)
        F = F.sort_values("time").reset_index(drop=True)
        mon = pd.DatetimeIndex(F.time).to_period("M")
        R = F.R.to_numpy(); lng = (F.dir.to_numpy() == 1).astype(np.int64)
        months = pd.period_range("2016-01", "2026-12", freq="M")
        for L_, K in itertools.product((3, 6, 12), (1, 5, 10)):
            nmin = {3: 20, 6: 40, 12: 80}[L_]
            for mode in ("reselect", "ride"):
                held = None
                for M in months:
                    win = np.asarray((mon >= M - L_) & (mon < M))
                    test = np.asarray(mon == M)
                    if win.sum() < 100 or test.sum() == 0:
                        continue
                    C, var = make_conditions(F, win)
                    sub = win | test
                    Cs = C[:, sub]; Rs = R[sub]; ws = win[sub]; ls = lng[sub]
                    if held is None or mode == "reselect":
                        held = top_gates(Cs, var, Rs, ws, ls, nmin, K)
                    if not held:
                        continue
                    m = np.zeros(test.sum(), bool)
                    Ct = C[:, test]
                    for (i, j, k) in held:
                        m |= Ct[i] & Ct[j] & Ct[k]
                    r = R[test][m]
                    rows.append(dict(stop=["body", "wick"][st], lookback=L_, K=K, mode=mode, month=str(M),
                                     trades=len(r), R=r.sum()))
                    if mode == "ride" and r.sum() < 0:
                        held = None
            print(f"stop {st} done", flush=True)
    D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, "gold_adaptive_monthly.csv"), index=False)
    D["year"] = D.month.str[:4].astype(int)
    S = D.groupby(["stop", "lookback", "K", "mode"]).agg(trades=("trades", "sum"), totalR=("R", "sum")).reset_index()
    S["avgR"] = S.totalR / S.trades
    yr = D.groupby(["stop", "lookback", "K", "mode", "year"]).R.sum().reset_index()
    pos = yr.groupby(["stop", "lookback", "K", "mode"]).R.apply(lambda x: f"{(x > 0).sum()}/{len(x)}").rename("positive_years")
    S = S.merge(pos.reset_index(), on=["stop", "lookback", "K", "mode"])
    S.to_csv(os.path.join(OUT, "gold_adaptive.csv"), index=False)
    pd.set_option("display.width", 200)
    print(S.round(3).to_string(index=False))
    print(f"\nshare of the 36 variants with positive total: {(S.totalR > 0).mean():.0%}; "
          f"median avg per trade {S.avgR.median():.3f}R")


if __name__ == "__main__":
    main()
