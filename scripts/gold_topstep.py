"""Replay the Reddit baseline trades through TopStep 50K combine rules, starting on every trade date."""
import os, numpy as np, pandas as pd
OUT = os.path.join(os.path.dirname(__file__), "..", "reports")
tr = pd.read_csv(os.path.join(OUT, "gold_reddit_baseline_trades.csv"), parse_dates=["entry_time"])
R = tr.R.to_numpy(); yr = tr.entry_time.dt.year.to_numpy()

def combine(start, risk_usd):
    bal = peak = 0.0; floor = -2000.0; best = 0.0
    for i in range(start, min(start + 120, len(R))):  # one trade = one day
        pnl = R[i] * risk_usd
        bal += pnl
        if bal <= floor: return 0, i - start + 1
        best = max(best, pnl)
        if bal > peak: peak = bal; floor = min(peak - 2000, 0)
        if bal >= max(3000, 2 * best): return 1, i - start + 1
    return 0, 120

rows = []
for risk in [250, 500, 1000]:
    res = np.array([combine(s, risk) for s in range(len(R) - 20)])
    y = yr[:len(res)]
    for label, m in [("2015-2025", y <= 2025), ("2026", y == 2026)]:
        rows.append({"risk_per_trade": risk, "start_years": label, "pass_rate": res[m, 0].mean(),
                     "median_days": np.median(res[m, 1])})
df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "gold_topstep.csv"), index=False)
print(df.round(3).to_string())
