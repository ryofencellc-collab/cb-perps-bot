"""Million-strategy search. See reports/million_prereg.md."""
import os
import sys
import time

import numpy as np
import pandas as pd
from numba import njit, prange

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "reports")
COINS = ["BTC", "ETH", "SOL", "XRP", "LTC", "BCH", "LINK", "DOT", "AVAX", "DOGE"]
ETFS = ["SPY", "QQQ", "IWM", "TLT", "IEF", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
SPLIT = pd.Timestamp("2023-01-01")
HOLDS = np.array([1, 3, 5, 10], np.int64)


def load_markets():
    mk = {}
    for s in COINS:
        d = pd.read_csv(os.path.join(ROOT, "data", f"{s}-USD_1h.csv.gz"))
        d.index = pd.to_datetime(d["time"], utc=True).dt.tz_localize(None)
        mk[s] = (d["close"].resample("1D").last().dropna(), 0.0013, 365)
    for s in ETFS:
        d = pd.read_csv(os.path.join(ROOT, "data", f"{s}_1d.csv.gz"), parse_dates=["date"]).set_index("date")
        mk[s] = (d.loc[d.index >= "2005-01-01", "adj_close"], 0.0002, 252)
    m1 = gold.load_m1()
    g = m1.set_index("et")["c"].groupby((m1["et"] - pd.Timedelta(hours=18)).dt.normalize().to_numpy()).last()
    g.index = pd.DatetimeIndex(g.index) + pd.Timedelta(days=1)
    mk["GOLD"] = (g, 0.0001, 252)
    return mk


def base_signals(c):
    """42 signals in {-1,0,1}, each known at the close of its day."""
    S = {}
    r = c.pct_change()
    for h in (2, 3, 5, 10, 20, 40, 60, 120, 250):
        S[f"mom{h}"] = np.sign(c.pct_change(h))
    for h in (5, 10, 20, 50, 100, 200):
        S[f"ma{h}"] = np.sign(c - c.rolling(h).mean())
    for f, s in ((5, 20), (10, 50), (20, 100), (50, 200)):
        S[f"x{f}_{s}"] = np.sign(c.rolling(f).mean() - c.rolling(s).mean())
    def rsi(n):
        d = c.diff(); up = d.clip(lower=0).ewm(alpha=1 / n).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1 / n).mean()
        return 100 - 100 / (1 + up / dn)
    r2, r14 = rsi(2), rsi(14)
    S["rsi2_10_90"] = (r2 < 10).astype(int) - (r2 > 90).astype(int)
    S["rsi2_20_80"] = (r2 < 20).astype(int) - (r2 > 80).astype(int)
    S["rsi14_30_70"] = (r14 < 30).astype(int) - (r14 > 70).astype(int)
    z = (c - c.rolling(20).mean()) / c.rolling(20).std()
    S["bb2"] = (z < -2).astype(int) - (z > 2).astype(int)
    S["bb1"] = (z < -1).astype(int) - (z > 1).astype(int)
    for n in (10, 20, 55):
        hi = c.rolling(n).max().shift(1); lo = c.rolling(n).min().shift(1)
        x = pd.Series(np.where(c > hi, 1, np.where(c < lo, -1, np.nan)), index=c.index).ffill().fillna(0)
        S[f"don{n}"] = x
    for d in range(5):
        S[f"dow{d}"] = (c.index.dayofweek == d).astype(int)
    mth = c.index.to_period("M")
    pos = pd.Series(np.arange(len(c)), index=c.index).groupby(mth).rank(method="first")
    cnt = pd.Series(1, index=c.index).groupby(mth).transform("size")
    S["tom"] = ((pos <= 3) | (pos == cnt)).astype(int)
    v20 = r.rolling(20).std(); v100 = r.rolling(100).std()
    S["lowvol"] = np.sign(v100 - v20)
    S["vol_rising"] = np.sign(v20 - v20.shift(5))
    dn = (r < 0).astype(int); up = (r > 0).astype(int)
    for n in (2, 3, 4):
        S[f"down{n}"] = (dn.rolling(n).sum() == n).astype(int)
        S[f"up{n}"] = (up.rolling(n).sum() == n).astype(int)
    S["near_high"] = (c >= 0.95 * c.rolling(250).max()).astype(int)
    df = pd.DataFrame(S, index=c.index).fillna(0).astype(np.int8)
    return df


@njit(parallel=True, cache=True)
def kernel(B, ret, split, cost, holds):
    nb, n = B.shape
    npairs = nb * (nb + 1) // 2
    nstrat = npairs * 4 * len(holds) * 3
    out = np.zeros((nstrat, 8), np.float64)  # tr_sum, tr_sq, tr_n, tr_act, ho_sum, ho_sq, ho_n, ho_act
    ids = np.zeros((nstrat, 6), np.int32)    # i, j, fi, fj, hold, mode
    for i in prange(nb):
        # index offset for pairs starting at i
        base_pair = i * nb - i * (i - 1) // 2
        for j in range(i, nb):
            p = base_pair + (j - i)
            for fl in range(4):
                fi = 1 if fl % 2 == 0 else -1
                fj = 1 if fl // 2 == 0 else -1
                if j == i and fl >= 2:
                    continue
                for hk in range(len(holds)):
                    k = holds[hk]
                    for mode in range(3):
                        sidx = ((p * 4 + fl) * len(holds) + hk) * 3 + mode
                        ids[sidx, 0] = i; ids[sidx, 1] = j; ids[sidx, 2] = fi; ids[sidx, 3] = fj
                        ids[sidx, 4] = k; ids[sidx, 5] = mode
                        cur = 0; left = 0; prev = 0
                        a0 = 0.0; a1 = 0.0; a2 = 0.0; a3 = 0.0; b0 = 0.0; b1 = 0.0; b2 = 0.0; b3 = 0.0
                        for t in range(n - 1):
                            x = fi * B[i, t]
                            if j != i:
                                y = fj * B[j, t]
                                raw = x if (x == y and x != 0) else 0
                            else:
                                raw = x
                            if mode == 1 and raw < 0:
                                raw = 0
                            if mode == 2 and raw > 0:
                                raw = 0
                            if raw != 0:
                                cur = raw; left = k - 1
                            elif left > 0:
                                left -= 1
                            else:
                                cur = 0
                            pnl = cur * ret[t + 1] - cost * abs(cur - prev)
                            prev = cur
                            if t + 1 < split:
                                a0 += pnl; a1 += pnl * pnl; a2 += 1; a3 += (cur != 0)
                            else:
                                b0 += pnl; b1 += pnl * pnl; b2 += 1; b3 += (cur != 0)
                        out[sidx, 0] = a0; out[sidx, 1] = a1; out[sidx, 2] = a2; out[sidx, 3] = a3
                        out[sidx, 4] = b0; out[sidx, 5] = b1; out[sidx, 6] = b2; out[sidx, 7] = b3
    return out, ids


def sharpe(s, sq, n, ann):
    m = s / np.maximum(n, 1)
    v = np.maximum(sq / np.maximum(n, 1) - m * m, 1e-18)
    return m / np.sqrt(v) * np.sqrt(ann), m / np.sqrt(v) * np.sqrt(n)


def main():
    t0 = time.time()
    mk = load_markets()
    frames = []
    for name, (c, cost, ann) in mk.items():
        c = c.dropna()
        B = base_signals(c)
        ret = c.pct_change().fillna(0).to_numpy()
        split = int(np.searchsorted(c.index.values, SPLIT.to_datetime64()))
        out, ids = kernel(B.to_numpy().T.copy(), ret, split, cost, HOLDS)
        keep = ids[:, 0] >= 0
        valid = ~((ids[:, 0] == ids[:, 1]) & (ids[:, 3] == -1))   # single signals have no fj flip
        out, ids = out[valid], ids[valid]
        tr_sh, tr_t = sharpe(out[:, 0], out[:, 1], out[:, 2], ann)
        ho_sh, ho_t = sharpe(out[:, 4], out[:, 5], out[:, 6], ann)
        bh_tr = sharpe(ret[1:split].sum(), (ret[1:split] ** 2).sum(), split - 1, ann)[0]
        bh_ho = sharpe(ret[split:].sum(), (ret[split:] ** 2).sum(), len(ret) - split, ann)[0]
        names = np.array(B.columns)
        f = pd.DataFrame({"market": name, "sig1": names[ids[:, 0]], "sig2": names[ids[:, 1]], "flip1": ids[:, 2],
                          "flip2": ids[:, 3], "hold": ids[:, 4], "mode": np.array(["both", "long", "short"])[ids[:, 5]],
                          "tr_active": out[:, 3], "tr_sharpe": tr_sh, "tr_t": tr_t, "ho_active": out[:, 7],
                          "ho_sharpe": ho_sh, "ho_t": ho_t, "bh_train": bh_tr, "bh_hold": bh_ho})
        f.loc[f.sig1 == f.sig2, ["sig2", "flip2"]] = ["", 0]
        frames.append(f)
        print(f"{name}: {len(f):,} strategies ({time.time()-t0:.0f}s)", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df = df[df.tr_active >= 100]
    print(f"\nTOTAL strategies evaluated: {len(df):,} in {time.time()-t0:.0f}s")
    df.to_parquet(os.path.join("/tmp", "million.parquet"))


if __name__ == "__main__":
    main()
