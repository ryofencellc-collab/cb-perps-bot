"""One-time holdout evaluation of the pre-registered finalists."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402

import lab_robust as RB  # noqa: E402
import lab_run as R  # noqa: E402
from bot import lab as L  # noqa: E402

_orig = R.base_signal
R.base_signal = lambda k, p, s: RB.blend_signal(p["cfgs"], s) if k == "blend" else _orig(k, p, s)
S = RB.SHORTLIST
S["C5 blend C1+C2+C3"] = {"kind": "blend", "params": {"cfgs": [S[k] for k in list(S)[:3]]}, "vol": 0.25, "band": 1.0}
FINAL = {"C5 (primary)": S["C5 blend C1+C2+C3"], "C1": S["C1 tsmom_ens btc_agree long_bias"],
         "C3": S["C3 ewmac_all btc_agree long_bias"],
         "baseline: vol-targeted buy&hold": {"kind": "long", "vol": 0.25, "band": 1.0},
         "old: tsmom 7d (paper now)": {"kind": "tsmom", "params": {"lookback_days": 7}, "vol": 0.40, "band": 0.5}}

if __name__ == "__main__":
    rows = []
    for name, cfg in FINAL.items():
        for costs in (1.0, 2.0):
            eq, segs, to = R.run_portfolio(cfg, "BE", R.HOLDOUT_START, R.END + pd.Timedelta(hours=1), cost_mult=costs)
            m = L.metrics(eq, segs, to)
            rows.append({"strategy": name, "costs": f"{costs:.0f}x", "return": round(m["return"] * 100, 1),
                         "sharpe": round(m["sharpe"], 2), "max_dd": round(m["max_drawdown"] * 100, 1),
                         "trades": m["trades"], "pf": round(m["profit_factor"], 2), "final_$": round(eq.iloc[-1], 0)})
            if costs == 1.0:
                eq.resample("1D").last().to_csv(f"reports/holdout_equity_{name.split()[0].strip(':')}.csv")
    out = pd.DataFrame(rows)
    print("holdout", R.HOLDOUT_START, "->", R.END)
    print(out.to_string(index=False))
    for s in ("BTC", "ETH"):
        d = R.DATA[s]
        h = d[d.index >= R.HOLDOUT_START]
        print(s, "price", round(h.close.iloc[0], 2), "->", round(h.close.iloc[-1], 2),
              f"({(h.close.iloc[-1] / h.close.iloc[0] - 1) * 100:.0f}%)")
    out.to_csv("reports/holdout_results.csv", index=False)
