"""Gates: trade a gold IFVG setup only when 2-3 threshold conditions are all met. Longs and shorts.

Setups: Reddit rules (15-min IFVG, body stop, 1:1) from all five session starts (scripts/gold_metalabel.py
features, all known at entry). Each variable gets three conditions from TRAINING terciles (low / mid / high);
binary variables get =0 / =1. Gates = every pair and triple of conditions on different variables.
Keep gates with >= 150 training trades and >= 30% longs and >= 30% shorts. Rank on 2015-2022 by t-stat,
Benjamini-Hochberg 5% across all gates tried, then check once on 2023-2026.
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sst

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold  # noqa: E402
from scripts import gold_lab as G  # noqa: E402
from scripts.gold_metalabel import features  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "reports")
SPLIT = pd.Timestamp("2023-01-01")


def bh(p, q=0.05):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    ok = p[o] <= q * np.arange(1, n + 1) / n
    k = np.max(np.where(ok)[0]) + 1 if ok.any() else 0
    out = np.zeros(n, bool); out[o[:k]] = True
    return out


def main():
    lab = gold.Lab(gold.load_m1())
    et = lab.et
    sess = (et - pd.Timedelta(hours=18)).normalize()
    rng = pd.Series(lab.mh, index=sess).groupby(level=0).max() - pd.Series(lab.ml, index=sess).groupby(level=0).min()
    atr = rng.rolling(14).mean().shift(1)
    pool = []
    for s in G.SESSIONS:
        x = G.run_one(lab, dict(G.BASELINE, session=s)); x["session_min"] = G.SESSIONS[s]; pool.append(x)
    P = pd.concat(pool, ignore_index=True)
    F = features(lab, P, atr); F["session_min"] = P["session_min"].to_numpy()
    F = F.drop(columns=["dir"])
    R = P["R"].to_numpy(); d = P["dir"].to_numpy()
    tr = np.asarray(pd.DatetimeIndex(P.entry_time) < SPLIT)
    # conditions
    conds, names, var_of = [], [], []
    for col in F.columns:
        x = F[col].to_numpy(dtype=float)
        if col in ("with_trend",):
            for v in (0, 1):
                conds.append(x == v); names.append(f"{col}={v}"); var_of.append(col)
        elif col in ("session_min", "dow"):
            for v in sorted(np.unique(x[~np.isnan(x)])):
                conds.append(x == v); names.append(f"{col}={int(v)}"); var_of.append(col)
        else:
            q1, q2 = np.nanquantile(x[tr], [1 / 3, 2 / 3])
            conds += [x <= q1, (x > q1) & (x < q2), x >= q2]
            names += [f"{col} low (<={q1:.3g})", f"{col} mid", f"{col} high (>={q2:.3g})"]
            var_of += [col] * 3
    C = np.array(conds)
    print(f"{len(P):,} setups, {len(names)} conditions on {F.shape[1]} variables", flush=True)
    rows = []
    tried = 0
    for k in (2, 3):
        for combo in itertools.combinations(range(len(names)), k):
            if len({var_of[i] for i in combo}) < k:
                continue
            tried += 1
            m = C[list(combo)].all(axis=0)
            mt = m & tr
            n = mt.sum()
            if n < 150:
                continue
            longs = (d[mt] == 1).mean()
            if longs < 0.3 or longs > 0.7:
                continue
            r = R[mt]; t = r.mean() / r.std(ddof=1) * np.sqrt(n)
            mh = m & ~tr; rh = R[mh]
            rows.append(dict(gate=" AND ".join(names[i] for i in combo), train_trades=int(n), train_longs=longs,
                             train_avgR=r.mean(), train_t=t, train_win=(r > 0).mean(),
                             hold_trades=int(mh.sum()), hold_avgR=rh.mean() if len(rh) else np.nan,
                             hold_longs=(d[mh] == 1).mean() if len(rh) else np.nan,
                             hold_win=(rh > 0).mean() if len(rh) else np.nan))
    D = pd.DataFrame(rows)
    D["p"] = 2 * sst.norm.sf(D.train_t.abs())
    # correction across every gate tried (including ones skipped for size/balance), positive only
    D = D.sort_values("p").reset_index(drop=True)
    D["survives"] = (D.p <= 0.05 * np.arange(1, len(D) + 1) / tried) & (D.train_t > 0)
    if D.survives.any():
        last = D[D.survives].index.max(); D.loc[:last, "survives"] = D.loc[:last, "train_t"] > 0
    D.to_csv(os.path.join(OUT, "gold_gates.csv.gz"), index=False, compression="gzip")
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 110)
    base_tr, base_ho = R[tr].mean(), R[~tr].mean()
    print(f"gates tried: {tried:,}; with enough balanced trades: {len(D):,}")
    print(f"no gate (all setups): train {base_tr:.3f}R, holdout {base_ho:.3f}R per trade")
    print(f"gates positive on training: {(D.train_avgR > 0).mean():.1%}; surviving the correction: {D.survives.sum()}")
    top = D.sort_values("train_t", ascending=False).head(15)
    print("\nTop 15 gates by training t-stat, and how they did on 2023-2026:")
    print(top[["gate", "train_trades", "train_longs", "train_avgR", "train_t", "hold_trades", "hold_longs", "hold_avgR"]].round(3).to_string(index=False))
    t100 = D.sort_values("train_t", ascending=False).head(100)
    print(f"\nTop 100 gates: training avg {t100.train_avgR.mean():.3f}R -> holdout avg {t100.hold_avgR.mean():.3f}R; "
          f"share positive on holdout {(t100.hold_avgR > 0).mean():.0%}")
    print(f"All gates: holdout avg {D.hold_avgR.mean():.3f}R; correlation of training and holdout result: "
          f"{D[['train_avgR', 'hold_avgR']].corr().iloc[0, 1]:.2f}")


if __name__ == "__main__":
    main()
