"""Gates v2: every untested combination on the gold IFVG.

Setups: IFVG from 5 session starts x timeframes (5, 15, 30 min) x stop types (body, wick, gap edge), 1:1,
MGC costs. 30 variables known at entry, incl. new ones: volume on the inversion candle, inversion candle
size, minutes after the open, session range so far, room to the prior session's high/low, reopen gap,
dollar / real-yield / VIX (publication-lagged, signed to the trade's direction).
Conditions: training terciles (low / mid / high) or categories. Gates: all pairs and triples of conditions
on different variables, per (timeframe, stop) setup set. Kept: >= 150 training trades, 30-70% longs.
Benjamini-Hochberg 5% across EVERY gate tried; survivors checked on 2023-2026; families checked for
threshold robustness separately.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from numba import njit, prange

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold  # noqa: E402
from scripts import gold_lab as G  # noqa: E402
from scripts.direction_macro import fred  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "reports")
SPLIT = np.datetime64("2023-01-01")
STOPS = {0: "body", 1: "wick", 2: "gap edge"}


def build(lab, tf, stop, atr, prev_hi, prev_lo, macro, step=1):
    B = lab.bars(tf)
    rows = []
    for sname, smin in G.SESSIONS.items():
        sig = lab.signals(smin, tf, 540, stop)
        tr = lab.run(sig, 1.0, 0.0)
        if not len(tr):
            continue
        b = sig["bar"].to_numpy(); d = sig["dir"].to_numpy(); ei = sig["entry_idx"].to_numpy()
        et = pd.DatetimeIndex(tr["entry_time"])
        skey = (et - pd.Timedelta(hours=18)).normalize()
        a = atr.reindex(skey).to_numpy()
        px = lab.mc[ei - 1]
        f = pd.DataFrame({"R": tr["R"].to_numpy(), "dir": d, "time": et, "risk": tr["risk"].to_numpy(),
                          "entry": tr["entry"].to_numpy(), "outcome": tr["outcome"].to_numpy(),
                          "exit_time": pd.DatetimeIndex(tr["exit_time"])})
        f["session"] = sname
        f["hour"] = et.hour + et.minute / 60
        _, mins = gold.session_ids(B["t"][b], smin)
        f["minutes_after_open"] = mins
        f["dow"] = et.dayofweek
        f["risk_bps"] = tr["risk"].to_numpy() / tr["entry"].to_numpy() * 1e4
        f["risk_atr"] = tr["risk"].to_numpy() / a
        f["atr_bps"] = a / px * 1e4
        f["volrank"] = tr["volrank"].to_numpy(); f["trendrank"] = tr["trendrank"].to_numpy()
        f["inv_body_atr"] = np.abs(B["c"][b] - B["o"][b]) / a
        f["inv_range_atr"] = (B["h"][b] - B["l"][b]) / a
        vv = pd.Series(B["v"]).rolling(20, min_periods=5).mean().shift(1).to_numpy()
        f["inv_volume_ratio"] = B["v"][b] / np.where(vv[b] > 0, vv[b], np.nan)
        # session range so far
        sid, _ = gold.session_ids(B["t"], smin)
        bars = pd.DataFrame({"sid": sid, "h": B["h"], "l": B["l"]})
        hi = bars.groupby("sid")["h"].cummax().to_numpy(); lo = bars.groupby("sid")["l"].cummin().to_numpy()
        f["session_range_atr"] = (hi[b] - lo[b]) / a
        ph = prev_hi.reindex(skey).to_numpy(); pl = prev_lo.reindex(skey).to_numpy()
        f["room_to_prior_extreme"] = np.where(d == 1, ph - px, px - pl) / a
        c = lab.mc
        for name, m in (("r1h_with", 60), ("r4h_with", 240), ("r1d_with", 1380), ("r5d_with", 6900)):
            f[name] = d * (px - c[np.maximum(ei - 1 - m // step, 0)]) / a
        ma20 = pd.Series(c).rolling(1380 * 20 // step, min_periods=1380 * 5 // step).mean().to_numpy()
        f["dist_ma20_with"] = d * (px - ma20[ei - 1]) / a
        f["with_trend"] = (np.sign(px - ma20[ei - 1]) == d).astype(int)
        # reopen gap: first price of the 18:00 session vs the last price before it
        s0 = np.searchsorted(lab.et_ns, (skey + pd.Timedelta(hours=18)).as_unit("ns").asi8)
        s0 = np.clip(s0, 1, len(c) - 1)
        f["reopen_gap_with"] = d * (lab.mo[s0] - c[s0 - 1]) / a
        day = et.normalize()
        for k, v in macro.items():
            val = v.reindex(day).to_numpy()
            f[k] = d * val if k.endswith("_with") else val
        rows.append(f)
    return pd.concat(rows, ignore_index=True)


@njit(parallel=True, cache=True)
def search(C, var, R, tr, lng, nmin):
    nc, n = C.shape
    ntr = tr.sum()
    out_n = np.zeros((nc, nc, nc), np.int32)
    out_t = np.zeros((nc, nc, nc), np.float32)
    out_l = np.zeros((nc, nc, nc), np.float32)
    out_hm = np.full((nc, nc, nc), np.nan, np.float32)
    out_hn = np.zeros((nc, nc, nc), np.int32)
    out_trm = np.zeros((nc, nc, nc), np.float32)
    for i in prange(nc):
        for j in range(i + 1, nc):
            if var[j] == var[i]:
                continue
            for k in range(j, nc):     # k == j means a pair
                if k != j and (var[k] == var[i] or var[k] == var[j]):
                    continue
                s = 0.0; ss = 0.0; m = 0; nl = 0; hs = 0.0; hm = 0
                for t in range(n):
                    if C[i, t] and C[j, t] and C[k, t]:
                        if tr[t]:
                            s += R[t]; ss += R[t] * R[t]; m += 1; nl += lng[t]
                        else:
                            hs += R[t]; hm += 1
                out_n[i, j, k] = m
                if m >= nmin:
                    mu = s / m; var_ = ss / m - mu * mu
                    out_t[i, j, k] = mu / np.sqrt(max(var_, 1e-12)) * np.sqrt(m)
                    out_trm[i, j, k] = mu
                    out_l[i, j, k] = nl / m
                    if hm > 0:
                        out_hm[i, j, k] = hs / hm
                    out_hn[i, j, k] = hm
    return out_n, out_t, out_l, out_hm, out_hn, out_trm


def main():
    t0 = time.time()
    lab = gold.Lab(gold.load_m1())
    et = lab.et
    skey = (et - pd.Timedelta(hours=18)).normalize()
    hi = pd.Series(lab.mh, index=skey).groupby(level=0).max(); lo = pd.Series(lab.ml, index=skey).groupby(level=0).min()
    atr = (hi - lo).rolling(14).mean().shift(1)
    prev_hi, prev_lo = hi.shift(1), lo.shift(1)
    didx = pd.date_range("2014-01-01", "2026-12-31")
    dollar = fred("DTWEXBGS", didx); ry = fred("DGS10", didx) - fred("T5YIE", didx); vix = fred("VIXCLS", didx)
    macro = {"dollar_change_1m_with": np.log(dollar / dollar.shift(30)), "real_yield_change_1m_with": ry - ry.shift(30),
             "vix": vix, "vix_change_1w": np.log(vix / vix.shift(7))}
    allg = []
    tried = 0
    for tf in (5, 15, 30):
        for st in STOPS:
            F = build(lab, tf, st, atr, prev_hi, prev_lo, macro)
            trm = np.asarray(pd.DatetimeIndex(F.time).values < SPLIT)
            feats = [c for c in F.columns if c not in ("R", "dir", "time", "risk", "entry", "outcome", "exit_time")]
            conds, names, var = [], [], []
            for vi, col in enumerate(feats):
                x = F[col]
                if col in ("session", "dow", "with_trend"):
                    for v in sorted(x.unique()):
                        conds.append((x == v).to_numpy()); names.append(f"{col}={v}"); var.append(vi)
                else:
                    x = x.to_numpy(float)
                    q1, q2 = np.nanquantile(x[trm], [1 / 3, 2 / 3])
                    conds += [x <= q1, (x > q1) & (x < q2), x >= q2]
                    names += [f"{col}<={q1:.3g}", f"{col} mid({q1:.3g}-{q2:.3g})", f"{col}>={q2:.3g}"]
                    var += [vi] * 3
            C = np.array(conds, dtype=np.bool_)
            var = np.array(var, np.int64)
            N, T, L, HM, HN, TRM = search(C, var, F.R.to_numpy(), trm, (F.dir.to_numpy() == 1).astype(np.int64), 150)
            nc = len(names)
            ii, jj, kk = np.nonzero(N >= 0)
            valid = (jj > ii) & (kk >= jj) & (var[ii] != var[jj]) & ((kk == jj) | ((var[kk] != var[ii]) & (var[kk] != var[jj])))
            tried += int(valid.sum())
            keep = valid & (N[ii, jj, kk] >= 150) & (L[ii, jj, kk] >= 0.3) & (L[ii, jj, kk] <= 0.7)
            ii, jj, kk = ii[keep], jj[keep], kk[keep]
            g = pd.DataFrame({"tf": tf, "stop": STOPS[st],
                              "gate": [names[a] + " AND " + names[b] + ("" if c == b else " AND " + names[c]) for a, b, c in zip(ii, jj, kk)],
                              "train_trades": N[ii, jj, kk], "train_longs": L[ii, jj, kk], "train_avgR": TRM[ii, jj, kk],
                              "train_t": T[ii, jj, kk], "hold_trades": HN[ii, jj, kk], "hold_avgR": HM[ii, jj, kk]})
            allg.append(g)
            print(f"tf {tf}, stop {STOPS[st]}: {len(F):,} setups, {nc} conditions, {len(g):,} gates kept "
                  f"(all-setups avg train {F.R[trm].mean():.3f}R) {time.time()-t0:.0f}s", flush=True)
    D = pd.concat(allg, ignore_index=True)
    from scipy import stats as sst
    D["p"] = 2 * sst.norm.sf(D.train_t.abs())
    D = D.sort_values("p").reset_index(drop=True)
    thr = 0.05 * np.arange(1, len(D) + 1) / tried
    ok = (D.p.to_numpy() <= thr)
    last = np.max(np.where(ok)[0]) if ok.any() else -1
    D["survives"] = (np.arange(len(D)) <= last) & (D.train_t > 0)
    D.to_parquet("/tmp/gates2.parquet")
    S = D[D.survives]
    print(f"\ngates tried: {tried:,}; kept: {len(D):,}; survive correction: {len(S):,}")
    if len(S):
        print(f"survivors positive on 2023-2026: {(S.hold_avgR > 0).mean():.0%}; avg holdout {S.hold_avgR.mean():.3f}R; "
              f"avg training {S.train_avgR.mean():.3f}R")
        print(S.groupby(["tf", "stop"]).agg(n=("gate", "size"), hold=("hold_avgR", "mean")).round(3).to_string())
        pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 120)
        print(S.sort_values("train_t", ascending=False)[["tf", "stop", "gate", "train_trades", "train_avgR", "train_t",
                                                         "hold_trades", "hold_avgR"]].head(40).round(3).to_string(index=False))
        S.to_csv(os.path.join(OUT, "gold_gates2_survivors.csv"), index=False)


if __name__ == "__main__":
    main()
