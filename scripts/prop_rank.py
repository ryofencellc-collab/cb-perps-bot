"""Rank futures prop firms by expected value for a ZERO-edge trader (one coin-flip trade a day).

Firm parameters are 50K plans as published/reported Dec 2026; uncertain items are marked in FIRMS.
Payout modes:
  0 'windays'     : N days with P&L >= thr since last payout; withdraw min(frac*balance, cap)
  1 'consistency' : >= min days, best day <= c x cycle profit; withdraw min(frac*balance, cap)
  2 'buffer'      : withdraw everything above `buffer` (if best day <= c x total profit, c=0 means none), cap/day
After the first payout the loss floor locks (at `lock` above start).
"""
import itertools
import os

import numpy as np
import pandas as pd
from numba import njit

OUT = os.path.join(os.path.dirname(__file__), "..", "reports")

FIRMS = {
    # name: eval_fee, monthly(0/1), activation, eval_consistency, min_days,
    #       payout_mode, n_days, thr, c, frac, cap, buffer, split, max_payouts, lock, note
    "Topstep 50K standard": dict(fee=49, monthly=1, act=149, ec=0.5, md=2, mode=0, n=5, thr=150, c=0, frac=0.5,
                                 cap=2000, buf=0, split=0.9, maxp=99, lock=0,
                                 note="official help center"),
    "Topstep 50K consistency": dict(fee=49, monthly=1, act=149, ec=0.5, md=2, mode=1, n=3, thr=0, c=0.4, frac=0.5,
                                    cap=3000, buf=0, split=0.9, maxp=99, lock=0, note="official help center"),
    "LucidFlex 50K": dict(fee=149, monthly=0, act=0, ec=0.5, md=2, mode=0, n=5, thr=150, c=0, frac=0.5, cap=2000,
                          buf=0, split=0.9, maxp=5, lock=0,
                          note="profit-day threshold assumed $150; stops after 5 payouts (then live review)"),
    "MyFundedFutures Rapid EOD 50K": dict(fee=157, monthly=0, act=0, ec=0.5, md=4, mode=2, n=1, thr=0, c=0.3,
                                          frac=1.0, cap=10000, buf=2100, split=0.9, maxp=99, lock=100,
                                          note="eval consistency assumed 50%; 30% applied to payouts"),
    "Take Profit Trader 50K": dict(fee=170, monthly=1, act=130, ec=0.5, md=5, mode=2, n=1, thr=0, c=0.0,
                                   frac=1.0, cap=1e9, buf=2000, split=0.8, maxp=99, lock=0,
                                   note="eval consistency/min days assumed; PRO intraday trail ~ EOD for 1 trade/day"),
}


@njit(cache=True)
def campaign(seed, n, rc, rrc, rx, rrx, cost, fee, monthly, act, ec, md, mode, nd, thr, c, frac, cap, buf,
             split, maxp, lock):
    np.random.seed(seed)
    fees = np.zeros(n); paid = np.zeros(n); passed = np.zeros(n)
    for k in range(n):
        bal = 0.0; peak = 0.0; floor = -2000.0; best = 0.0; d = 0; ok = False
        pc = 1.0 / (1.0 + rrc)
        while True:
            d += 1
            pnl = (rrc * rc if np.random.random() < pc else -rc) - cost * rc
            bal += pnl
            if bal <= floor:
                break
            if pnl > best:
                best = pnl
            if bal > peak:
                peak = bal; floor = min(peak - 2000.0, 0.0)
            tgt = 3000.0
            if ec > 0:
                tgt = max(3000.0, best / ec)
            if bal >= tgt and d >= md:
                ok = True; break
            if d > 400:
                break
        fees[k] = fee * (1 + (d - 1) // 21) if monthly == 1 else fee
        if not ok:
            continue
        passed[k] = 1.0; fees[k] += act
        bal = 0.0; peak = 0.0; floor = -2000.0; locked = False; npay = 0
        cyc_p = 0.0; cyc_best = 0.0; cyc_d = 0; wins = 0; tot_best = 0.0
        px = 1.0 / (1.0 + rrx)
        for t in range(250):
            pnl = (rrx * rx if np.random.random() < px else -rx) - cost * rx
            bal += pnl
            if bal <= floor:
                break
            if not locked and bal > peak:
                peak = bal
                floor = min(peak - 2000.0, lock)
            cyc_p += pnl; cyc_d += 1
            if pnl > cyc_best:
                cyc_best = pnl
            if pnl > tot_best:
                tot_best = pnl
            if pnl >= thr and pnl > 0:
                wins += 1
            w = 0.0
            if mode == 0:
                if wins >= nd and bal > 0 and (npay == 0 or cyc_p > 0):
                    w = min(frac * bal, cap)
            elif mode == 1:
                if cyc_d >= nd and cyc_p > 0 and cyc_best <= c * cyc_p and bal > 0:
                    w = min(frac * bal, cap)
            else:
                if bal > buf and (c == 0.0 or tot_best <= c * bal):
                    w = min(bal - buf, cap)
            if w >= 125.0:
                paid[k] += split * w; bal -= w; npay += 1
                locked = True; floor = lock if mode == 2 else 0.0
                cyc_p = 0.0; cyc_best = 0.0; cyc_d = 0; wins = 0
                if npay >= maxp:
                    break
    return fees, paid, passed


def ev(firm, rc, rrc, rx, rrx, cost=0.05, n=20000, seed=1):
    p = FIRMS[firm]
    f, pd_, ps = campaign(seed, n, rc, rrc, rx, rrx, cost, p["fee"], p["monthly"], p["act"], p["ec"], p["md"],
                          p["mode"], p["n"], p["thr"], p["c"], p["frac"], p["cap"], p["buf"], p["split"],
                          p["maxp"], p["lock"])
    return dict(firm=firm, rc=rc, rrc=rrc, rx=rx, rrx=rrx, pass_rate=ps.mean(), fees=f.mean(), payout=pd_.mean(),
                ev=pd_.mean() - f.mean(), paid_any=(pd_ > 0).mean())


def main():
    rows = []
    for firm in FIRMS:
        for rc, rrc, rx, rrx in itertools.product([150, 250, 400, 600, 1000], [0.5, 1.0, 2.0, 3.0],
                                                  [100, 160, 250, 400, 600], [0.5, 1.0, 1.5, 2.0]):
            if rc * rrc > 1500:
                continue
            rows.append(ev(firm, rc, rrc, rx, rrx, n=8000))
        print("done", firm, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "prop_rank_grid.csv.gz"), index=False, compression="gzip")
    best = df.loc[df.groupby("firm")["ev"].idxmax()]
    # re-run each firm's best plan with a fresh seed and more paths (no selection bias)
    final = []
    for r in best.itertuples():
        x = ev(r.firm, r.rc, r.rrc, r.rx, r.rrx, n=100000, seed=99)
        x10 = ev(r.firm, r.rc, r.rrc, r.rx, r.rrx, cost=0.10, n=50000, seed=7)
        x["ev_at_10pct_cost"] = x10["ev"]; x["ev_per_fee_dollar"] = x["ev"] / x["fees"]; x["note"] = FIRMS[r.firm]["note"]
        final.append(x)
    fin = pd.DataFrame(final).sort_values("ev", ascending=False)
    fin.to_csv(os.path.join(OUT, "prop_rank.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print(fin.drop(columns="note").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
