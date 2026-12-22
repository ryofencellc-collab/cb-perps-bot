"""Straight math: expected value of the TopStep 50K program for a trader with ZERO edge.

Each trading day = one trade with a fixed stop (risk r dollars) and target (RR x r).
Zero edge: win probability = 1 / (1 + RR), so expected R before costs is exactly 0.
Costs: COST_FRAC x r per trade (default 5%: ~$2 per MNQ micro on a 20-point stop).

Combine (50K): $49 per 21 trading days, $2,000 end-of-day trailing max loss (stops trailing at start),
$3,000 target, best day <= 50% of profit (target becomes 2x best day otherwise). Pass -> $149 activation.
XFA: $2,000 trailing max loss until the first payout, then the floor is $0.
  standard path: 5 days of $150+ since last payout; withdraw min(50% balance, $2,000).
  consistency path: >= 3 days, best day <= 40% of profit since last payout; withdraw min(50%, $3,000).
Trader keeps 90%. XFA traded until it fails or MAX_XFA_DAYS.
"""
import itertools
import os

import numpy as np
import pandas as pd
from numba import njit

OUT = os.path.join(os.path.dirname(__file__), "..", "reports")
MAX_XFA_DAYS = 250


@njit(cache=True)
def campaign(rng_seed, n, rc, rrc, rx, rrx, path, cost_frac, edge):
    np.random.seed(rng_seed)
    fees = np.zeros(n); paid = np.zeros(n); passed = np.zeros(n); days_c = np.zeros(n)
    for k in range(n):
        # ---------------- combine
        bal = 0.0; peak = 0.0; floor = -2000.0; best = 0.0; d = 0
        pc = 1.0 / (1.0 + rrc) + edge
        ok = False
        while True:
            d += 1
            if np.random.random() < pc:
                pnl = rrc * rc - cost_frac * rc
            else:
                pnl = -rc - cost_frac * rc
            bal += pnl
            if bal <= floor:
                break
            if pnl > best:
                best = pnl
            if bal > peak:
                peak = bal
                floor = min(peak - 2000.0, 0.0)
            if bal >= max(3000.0, 2.0 * best):
                ok = True
                break
        fees[k] = 49.0 * (1 + (d - 1) // 21)
        days_c[k] = d
        if not ok:
            continue
        passed[k] = 1.0
        fees[k] += 149.0
        # ---------------- express funded account
        bal = 0.0; peak = 0.0; floor = -2000.0; first = True
        cyc_profit = 0.0; cyc_best = 0.0; cyc_days = 0; win_days = 0
        px = 1.0 / (1.0 + rrx) + edge
        for t in range(MAX_XFA_DAYS):
            if np.random.random() < px:
                pnl = rrx * rx - cost_frac * rx
            else:
                pnl = -rx - cost_frac * rx
            bal += pnl
            if bal <= floor:
                break
            if first and bal > peak:
                peak = bal
                floor = min(peak - 2000.0, 0.0)
            cyc_profit += pnl; cyc_days += 1
            if pnl > cyc_best:
                cyc_best = pnl
            if pnl >= 150.0:
                win_days += 1
            elig = False
            cap = 2000.0
            if path == 0:
                elig = win_days >= 5 and (first or cyc_profit > 0) and bal > 0
            else:
                cap = 3000.0
                elig = cyc_days >= 3 and cyc_profit > 0 and cyc_best <= 0.4 * cyc_profit and bal > 0
            if elig:
                w = min(0.5 * bal, cap)
                if w >= 125.0:
                    paid[k] += 0.9 * w
                    bal -= w
                    first = False
                    floor = 0.0
                    cyc_profit = 0.0; cyc_best = 0.0; cyc_days = 0; win_days = 0
    return fees, paid, passed, days_c


def evaluate(rc, rrc, rx, rrx, path, cost_frac=0.05, edge=0.0, n=20000, seed=1):
    f, p, ps, dc = campaign(seed, n, rc, rrc, rx, rrx, path, cost_frac, edge)
    return {"rc": rc, "rrc": rrc, "rx": rx, "rrx": rrx, "path": ["standard", "consistency"][path],
            "pass": ps.mean(), "fees": f.mean(), "payout": p.mean(), "ev": p.mean() - f.mean(),
            "ev_per_fee": (p.mean() - f.mean()) / f.mean(), "paid_any": (p > 0).mean(),
            "combine_days": dc.mean()}


def main():
    rows = []
    grid = itertools.product([150, 250, 400, 600, 1000], [0.5, 1.0, 2.0, 3.0],
                             [100, 160, 250, 400, 600], [0.5, 1.0, 1.5, 2.0], [0, 1])
    for rc, rrc, rx, rrx, path in grid:
        if rc * rrc > 1500:   # a single win day > 50% of target just raises the target
            continue
        rows.append(evaluate(rc, rrc, rx, rrx, path))
    df = pd.DataFrame(rows).sort_values("ev", ascending=False)
    df.to_csv(os.path.join(OUT, "prop_math_grid.csv"), index=False)
    pd.set_option("display.width", 220)
    print(f"{len(df)} sizing plans, zero edge, 5% costs")
    print(df.head(12).round(3).to_string(index=False))
    print("\nshare of plans with positive EV:", round((df.ev > 0).mean(), 3))
    best = df.iloc[0]
    sens = []
    for cf in [0.0, 0.05, 0.10, 0.15]:
        for e in [-0.03, -0.01, 0.0, 0.01]:
            r = evaluate(best.rc, best.rrc, best.rx, best.rrx, 0 if best.path == "standard" else 1, cf, e,
                         seed=7)
            sens.append({"cost_frac": cf, "winrate_shift": e, "ev": r["ev"], "pass": r["pass"],
                         "paid_any": r["paid_any"]})
    s = pd.DataFrame(sens); s.to_csv(os.path.join(OUT, "prop_math_sensitivity.csv"), index=False)
    print("\nbest plan, sensitivity to costs and edge:")
    print(s.pivot(index="cost_frac", columns="winrate_shift", values="ev").round(0).to_string())


if __name__ == "__main__":
    main()
