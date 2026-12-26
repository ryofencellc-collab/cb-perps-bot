"""Strategy rotation: do last year's winners keep winning? (Dillon's "ride the money printer" idea)

Universe: the million-search grammar (scripts/million.py), ~43k strategies per market, costs included.
Per market we keep each strategy's monthly P&L, then:
  1. Persistence: rank correlation of strategy performance in year Y vs Y+1.
  2. Yearly rotation: each January, trade the top 1 / 10 / 50 strategies by the PRIOR calendar year's
     Sharpe; compare with 50 random strategies and buy-and-hold.
  3. Ride until it fails (monthly): hold the strategy with the best trailing-12-month Sharpe; when its
     trailing-3-month P&L turns negative, switch to the current best. Log how long each ride lasts.
  4. Commonalities: what the top 100 of each year (hindsight, descriptive only) have in common.
No selection uses information from the period it is traded in.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from numba import njit, prange

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts import million as M  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "reports")
STOCKS = ["SPY", "QQQ", "IWM", "TLT", "IEF", "GLD", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
rng = np.random.default_rng(0)


@njit(parallel=True, cache=True)
def monthly_kernel(B, ret, month, nmonths, cost, holds):
    nb, n = B.shape
    npairs = nb * (nb + 1) // 2
    nstrat = npairs * 4 * len(holds) * 3
    out = np.zeros((nstrat, nmonths), np.float32)
    for i in prange(nb):
        base_pair = i * nb - i * (i - 1) // 2
        for j in range(i, nb):
            p = base_pair + (j - i)
            for fl in range(4):
                fi = 1 if fl % 2 == 0 else -1
                fj = 1 if fl // 2 == 0 else -1
                for hk in range(len(holds)):
                    k = holds[hk]
                    for mode in range(3):
                        sidx = ((p * 4 + fl) * len(holds) + hk) * 3 + mode
                        if j == i and fl >= 2:
                            continue
                        cur = 0; left = 0; prev = 0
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
                            out[sidx, month[t + 1]] += cur * ret[t + 1] - cost * abs(cur - prev)
                            prev = cur
    return out


def describe(nb, names, holds):
    """Decode strategy index -> (sig1, flip1, sig2, flip2, hold, mode)."""
    rows = []
    for i in range(nb):
        for j in range(i, nb):
            for fl in range(4):
                for k in holds:
                    for mode in ("both", "long", "short"):
                        fi = 1 if fl % 2 == 0 else -1; fj = 1 if fl // 2 == 0 else -1
                        rows.append((names[i], fi, names[j] if j != i else "", fj if j != i else 0, k, mode,
                                     j == i and fl >= 2))
    return pd.DataFrame(rows, columns=["sig1", "flip1", "sig2", "flip2", "hold", "mode", "invalid"])


def sharpe_rows(X):
    m = X.mean(axis=1); s = X.std(axis=1)
    return np.where(s > 0, m / np.where(s > 0, s, 1), -np.inf) * np.sqrt(12)


def family(s):
    return "".join(ch for ch in s if not ch.isdigit()).rstrip("_") if s else ""


def main():
    t0 = time.time()
    mk = M.load_markets()
    for s in ["GLD"]:
        d = pd.read_csv(os.path.join(ROOT, "data", f"{s}_1d.csv.gz"), parse_dates=["date"]).set_index("date")
        mk[s] = (d["adj_close"], 0.0002, 252)
    # full stock history (million.py trimmed ETFs to 2005)
    for s in STOCKS:
        d = pd.read_csv(os.path.join(ROOT, "data", f"{s}_1d.csv.gz"), parse_dates=["date"]).set_index("date")
        mk[s] = (d["adj_close"], 0.0002, 252)
    mk.pop("GOLD", None)
    persist, yearly, rides, common, ridelog = [], [], [], [], []
    desc_cache = None
    for name, (c, cost, ann) in mk.items():
        cls = "crypto" if name in M.COINS else "stocks"
        c = c.dropna()
        B = M.base_signals(c)
        ret = c.pct_change().fillna(0).to_numpy()
        per = c.index.to_period("M")
        months = per.unique()
        month = np.searchsorted(months.asi8, per.asi8).astype(np.int64)
        X = monthly_kernel(B.to_numpy().T.copy(), ret, month, len(months), cost, M.HOLDS)
        if desc_cache is None:
            desc_cache = describe(B.shape[1], list(B.columns), M.HOLDS)
        valid = ~desc_cache["invalid"].to_numpy()
        X = X[valid]; D = desc_cache[valid].reset_index(drop=True)
        active = (np.abs(X) > 0).sum(axis=1) >= 24            # traded in at least 24 months
        X = X[active]; D = D[active].reset_index(drop=True)
        mret = pd.Series(ret, index=c.index).groupby(per).apply(lambda r: (1 + r).prod() - 1).to_numpy()
        years = np.array([m.year for m in months])
        uy = [y for y in np.unique(years) if (years == y).sum() == 12]
        # 1+2) yearly persistence and rotation
        for a, b in zip(uy[:-1], uy[1:]):
            sa = sharpe_rows(X[:, years == a]); sb = sharpe_rows(X[:, years == b])
            ok = np.isfinite(sa) & np.isfinite(sb)
            rho = pd.Series(sa[ok]).rank().corr(pd.Series(sb[ok]).rank())
            order = np.argsort(-np.where(np.isfinite(sa), sa, -1e9))
            nxt = X[:, years == b].sum(axis=1)               # next-year total return of each strategy
            row = dict(market=name, cls=cls, year=b, rank_corr=rho,
                       top1=nxt[order[0]], top10=nxt[order[:10]].mean(), top50=nxt[order[:50]].mean(),
                       bottom50=nxt[order[-50:]].mean(),
                       random50=nxt[rng.choice(len(nxt), 50, replace=False)].mean(),
                       buy_hold=np.prod(1 + mret[years == b]) - 1)
            yearly.append(row)
            # 4) commonalities of the year's top 100 (hindsight)
            top = np.argsort(-np.where(np.isfinite(sb), sb, -1e9))[:100]
            for idx in top:
                d = D.iloc[idx]
                common.append(dict(market=name, cls=cls, year=b, fam1=family(d.sig1), fam2=family(d.sig2),
                                   mode=d["mode"], hold=d.hold,
                                   trend_like=any(f in ("mom", "ma", "x", "don", "near_high", "up")
                                                  for f in (family(d.sig1), family(d.sig2))
                                                  if f) and d.flip1 == 1))
            persist.append(dict(market=name, cls=cls, year=b, rank_corr=rho))
        # 3) ride until it fails (monthly)
        nm = X.shape[1]
        held = -1; start = 0; pnl = np.zeros(nm)
        for t in range(12, nm):
            if held >= 0:
                pnl[t] = X[held, t]
            fail = held < 0 or X[held, max(0, t - 2):t + 1].sum() < 0
            if fail and t + 1 < nm:
                if held >= 0:
                    ridelog.append(dict(market=name, cls=cls, months=t - start + 1, strat=f"{D.sig1[held]}{'' if D.flip1[held] > 0 else '(flip)'}+{D.sig2[held]} {D['mode'][held]} h{D.hold[held]}"))
                held = int(np.argmax(sharpe_rows(X[:, t - 11:t + 1])))
                start = t + 1
        p = pd.Series(pnl[12:], index=months[12:])
        bh = pd.Series(mret[12:], index=months[12:])
        sh = lambda z: z.mean() / z.std() * np.sqrt(12) if z.std() > 0 else np.nan
        rides.append(dict(market=name, cls=cls, months=len(p), ride_ann=p.mean() * 12, ride_sharpe=sh(p),
                          bh_ann=bh.mean() * 12, bh_sharpe=sh(bh)))
        print(f"{name}: {X.shape[0]:,} active strategies, {len(months)} months ({time.time()-t0:.0f}s)", flush=True)

    Y = pd.DataFrame(yearly); P = pd.DataFrame(persist); R = pd.DataFrame(rides)
    C = pd.DataFrame(common); L = pd.DataFrame(ridelog)
    for nm_, df in [("rotation_yearly", Y), ("rotation_rides", R), ("rotation_common", C), ("rotation_ridelog", L)]:
        df.to_csv(os.path.join(OUT, f"{nm_}.csv.gz" if nm_ == "rotation_common" else f"{nm_}.csv"), index=False,
                  **({"compression": "gzip"} if nm_ == "rotation_common" else {}))
    pd.set_option("display.width", 220)
    print("\n1) Do winners keep winning? Rank correlation, year vs next year (0 = no link):")
    print(P.groupby("cls")["rank_corr"].describe()[["mean", "25%", "50%", "75%"]].round(3).to_string())
    print("\n2) Next-year return, averaged over markets and years:")
    print(Y.groupby("cls")[["top1", "top10", "top50", "bottom50", "random50", "buy_hold"]].mean().round(4).to_string())
    print("   share of market-years where last year's top 10 beat 50 random strategies:",
          Y.assign(w=Y.top10 > Y.random50).groupby("cls")["w"].mean().round(2).to_dict())
    print("\n2b) By year (average across markets in class), top10 vs random50 vs buy-hold:")
    print(Y.groupby(["cls", "year"])[["top10", "random50", "buy_hold"]].mean().round(3).unstack(0).to_string())
    print("\n3) Ride until it fails:")
    print(R.groupby("cls")[["ride_ann", "ride_sharpe", "bh_ann", "bh_sharpe"]].mean().round(3).to_string())
    print("   median ride length (months):", L.groupby("cls")["months"].median().to_dict(),
          " rides:", L.groupby("cls").size().to_dict())
    print("\n4) What each year's top 100 have in common (hindsight):")
    print(C.groupby(["cls", "year"]).agg(trend_like=("trend_like", "mean"),
                                       long_only=("mode", lambda m: (m == "long").mean()),
                                       short_only=("mode", lambda m: (m == "short").mean())).round(2).unstack(0).to_string())


if __name__ == "__main__":
    main()
