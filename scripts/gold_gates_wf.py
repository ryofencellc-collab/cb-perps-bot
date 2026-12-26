"""Walk-forward gate selection on gold: does the gate METHOD work, not just the two gates found once?

For each year Y = 2018..2026: tercile cutoffs and the gate search use ONLY years before Y; gates that pass
Benjamini-Hochberg 5% (positive, >= 150 trades, 30-70% longs) are traded in year Y (union of their trades,
each setup counted once). Also a looser rule: top 10 gates by t-stat. 15-minute IFVG, all five sessions,
body and wick stops, 1:1, MGC costs.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sst

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold  # noqa: E402
from scripts.gold_gates2 import build, search  # noqa: E402
from scripts.direction_macro import fred  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "reports")


def conditions(F, train):
    feats = [c for c in F.columns if c not in ("R", "dir", "time", "risk", "entry", "outcome", "exit_time")]
    conds, names, var = [], [], []
    for vi, col in enumerate(feats):
        x = F[col]
        if col in ("session", "dow", "with_trend"):
            for v in sorted(x.unique()):
                conds.append((x == v).to_numpy()); names.append(f"{col}={v}"); var.append(vi)
        else:
            x = x.to_numpy(float)
            q1, q2 = np.nanquantile(x[train], [1 / 3, 2 / 3])
            conds += [x <= q1, (x > q1) & (x < q2), x >= q2]
            names += [f"{col}<={q1:.3g}", f"{col} mid", f"{col}>={q2:.3g}"]; var += [vi] * 3
    return np.array(conds, dtype=np.bool_), names, np.array(var, np.int64)


def main():
    lab = gold.Lab(gold.load_m1()); et = lab.et
    skey = (et - pd.Timedelta(hours=18)).normalize()
    hi = pd.Series(lab.mh, index=skey).groupby(level=0).max(); lo = pd.Series(lab.ml, index=skey).groupby(level=0).min()
    atr = (hi - lo).rolling(14).mean().shift(1)
    didx = pd.date_range("2014-01-01", "2026-12-31")
    dollar = fred("DTWEXBGS", didx); ry = fred("DGS10", didx) - fred("T5YIE", didx); vix = fred("VIXCLS", didx)
    macro = {"dollar_change_1m_with": np.log(dollar / dollar.shift(30)), "real_yield_change_1m_with": ry - ry.shift(30),
             "vix": vix, "vix_change_1w": np.log(vix / vix.shift(7))}
    sets = {st: build(lab, 15, st, atr, hi.shift(1), lo.shift(1), macro) for st in (0, 1)}
    rows, log = [], []
    for Y in range(2018, 2027):
        picked = {"survivors": [], "top10": []}
        for st, Fall in sets.items():
            yr = pd.DatetimeIndex(Fall.time).year
            F = Fall[yr <= Y].reset_index(drop=True)
            fy = pd.DatetimeIndex(F.time).year
            train = np.asarray(fy < Y)
            C, names, var = conditions(F, train)
            N, T, L, HM, HN, TRM = search(C, var, F.R.to_numpy(), train, (F.dir.to_numpy() == 1).astype(np.int64), 150)
            ii, jj, kk = np.nonzero(N >= 0)
            valid = (jj > ii) & (kk >= jj) & (var[ii] != var[jj]) & ((kk == jj) | ((var[kk] != var[ii]) & (var[kk] != var[jj])))
            tried = int(valid.sum())
            keep = valid & (N[ii, jj, kk] >= 150) & (L[ii, jj, kk] >= 0.3) & (L[ii, jj, kk] <= 0.7) & (T[ii, jj, kk] > 0)
            ii, jj, kk = ii[keep], jj[keep], kk[keep]
            t = T[ii, jj, kk].astype(float)
            p = 2 * sst.norm.sf(t)
            o = np.argsort(p)
            ok = p[o] <= 0.05 * np.arange(1, len(p) + 1) / tried
            nsurv = (np.max(np.where(ok)[0]) + 1) if ok.any() else 0
            test = ~train
            for rule, idx in (("survivors", o[:nsurv]), ("top10", np.argsort(-t)[:10])):
                for q in idx:
                    m = C[ii[q]] & C[jj[q]] & C[kk[q]] & test
                    picked[rule].append(F.loc[m, ["time", "session", "R"]].assign(stop=st))
            log.append(dict(year=Y, stop=["body", "wick"][st], gates_tried=tried, survivors=int(nsurv)))
        for rule, parts in picked.items():
            if parts:
                x = pd.concat(parts).drop_duplicates(["time", "session", "stop"]).drop_duplicates(["time", "session"])
                rows.append(dict(year=Y, rule=rule, trades=len(x), avgR=x.R.mean(), totalR=x.R.sum()))
            else:
                rows.append(dict(year=Y, rule=rule, trades=0, avgR=np.nan, totalR=0.0))
        print(Y, [r for r in rows if r["year"] == Y], flush=True)
    R = pd.DataFrame(rows); L_ = pd.DataFrame(log)
    R.to_csv(os.path.join(OUT, "gold_gates_walkforward.csv"), index=False)
    pd.set_option("display.width", 200)
    print(L_.to_string(index=False))
    print(R.round(3).to_string(index=False))
    for rule in ("survivors", "top10"):
        x = R[R.rule == rule]
        print(f"{rule}: {int(x.trades.sum())} trades, total {x.totalR.sum():.1f}R, "
              f"avg {x.totalR.sum() / max(x.trades.sum(), 1):.3f}R per trade, positive years {(x.totalR > 0).sum()}/{(x.trades > 0).sum()}")


if __name__ == "__main__":
    main()
