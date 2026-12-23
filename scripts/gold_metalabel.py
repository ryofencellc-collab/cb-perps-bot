"""Meta-labeling: score each IFVG setup with every variable known at entry, take only high-scoring ones.

Trades: the Reddit rules (15-minute IFVG, body stop, 1:1), (A) his 6pm session only, (B) all five session
starts pooled (more data; session is a feature). Features use only data up to the entry minute.
Models: logistic regression and gradient boosting, trained on 2015-2022. Rule fixed in advance: take trades
whose predicted win chance is in the top 40% of training predictions (threshold set on training data only).
One run on 2023-2026.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold  # noqa: E402
from scripts import gold_lab as G  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "reports")
SPLIT = pd.Timestamp("2023-01-01")


def features(lab, tr, atr_by_sess):
    c = lab.mc
    ei = np.searchsorted(lab.et.asi8, pd.DatetimeIndex(tr["entry_time"]).as_unit("ns").asi8)
    ei = np.clip(ei, 1440 * 5 + 1, len(c) - 1)
    d = tr["dir"].to_numpy()
    px = c[ei - 1]
    sess = (pd.DatetimeIndex(tr["entry_time"]) - pd.Timedelta(hours=18)).normalize()
    atr = atr_by_sess.reindex(sess).to_numpy()
    f = pd.DataFrame(index=tr.index)
    f["dir"] = d
    et = pd.DatetimeIndex(tr["entry_time"])
    f["hour"] = et.hour + et.minute / 60
    f["dow"] = et.dayofweek
    f["risk_bps"] = tr["risk"].to_numpy() / tr["entry"].to_numpy() * 1e4
    f["risk_atr"] = tr["risk"].to_numpy() / atr
    f["atr_bps"] = atr / px * 1e4
    for name, m in [("r1h", 60), ("r4h", 240), ("r1d", 1380), ("r5d", 1380 * 5)]:
        f[name + "_with"] = d * (px - c[ei - 1 - m]) / atr          # move in the trade's direction, in ATRs
    ma20 = pd.Series(c).rolling(1380 * 20, min_periods=1380 * 5).mean().to_numpy()
    f["dist_ma20_with"] = d * (px - ma20[ei - 1]) / atr
    f["volrank"] = tr["volrank"].to_numpy()
    f["trendrank"] = tr["trendrank"].to_numpy()
    f["with_trend"] = (tr["dir"].to_numpy() == np.sign(np.nan_to_num(f["dist_ma20_with"].to_numpy() * d)) * 1)
    f["with_trend"] = (np.sign(px - ma20[ei - 1]) == d).astype(int)
    return f


def evaluate(name, tr, f):
    y = (tr["R"] > 0).astype(int).to_numpy(); R = tr["R"].to_numpy()
    t = pd.DatetimeIndex(tr["entry_time"]); trm = t < SPLIT
    X = f.fillna(f[trm].median())
    rows = []
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
        "boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, max_iter=200,
                                                   min_samples_leaf=80, l2_regularization=1.0, random_state=0),
    }
    rows.append(dict(set=name, model="take every trade", train_avgR=R[trm].mean(), hold_trades=int((~trm).sum()),
                     hold_avgR=R[~trm].mean(), hold_win=(R[~trm] > 0).mean(), hold_auc=np.nan))
    for mname, mdl in models.items():
        mdl.fit(X[trm], y[trm])
        p_tr = mdl.predict_proba(X[trm])[:, 1]; p_ho = mdl.predict_proba(X[~trm])[:, 1]
        thr = np.quantile(p_tr, 0.60)
        take = p_ho >= thr
        Rh = R[~trm][take]
        by = pd.Series(Rh, index=t[~trm][take]).groupby(t[~trm][take].year).sum()
        rows.append(dict(set=name, model=mname, train_avgR=R[trm][p_tr >= thr].mean(),
                         hold_trades=int(take.sum()), hold_avgR=Rh.mean() if len(Rh) else np.nan,
                         hold_win=(Rh > 0).mean() if len(Rh) else np.nan,
                         hold_auc=roc_auc_score(y[~trm], p_ho),
                         hold_pos_years=int((by > 0).sum())))
        rows[-1]["skipped_avgR"] = R[~trm][~take].mean()
    return rows


def main():
    lab = gold.Lab(gold.load_m1())
    et = lab.et
    sess = (et - pd.Timedelta(hours=18)).normalize()
    rng = pd.Series(lab.mh, index=sess).groupby(level=0).max() - pd.Series(lab.ml, index=sess).groupby(level=0).min()
    atr = rng.rolling(14).mean().shift(1)
    rows = []
    base = G.run_one(lab, G.BASELINE)
    rows += evaluate("A: his rules (6pm)", base, features(lab, base, atr))
    pool = []
    for s in G.SESSIONS:
        cfg = dict(G.BASELINE, session=s)
        x = G.run_one(lab, cfg); x["session_min"] = G.SESSIONS[s]; pool.append(x)
    P = pd.concat(pool, ignore_index=True)
    fP = features(lab, P, atr); fP["session_min"] = P["session_min"].to_numpy()
    rows += evaluate("B: all 5 sessions pooled", P, fP)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "gold_metalabel.csv"), index=False)
    pd.set_option("display.width", 220)
    print(res.round(3).to_string(index=False))
    print("\nAUC 0.5 = no better than a coin flip at telling winners from losers.")


if __name__ == "__main__":
    main()
