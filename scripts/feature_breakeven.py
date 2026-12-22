"""For each survivor-built forecast: gross edge before costs, and the per-side cost that would break even."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts import feature_screen as F

trn = pd.read_csv(os.path.join(F.OUT, "feature_screen.csv"))
btc = F.load_crypto("BTC"); data = {}
for s in F.CRYPTO:
    f, tg, vol = F.hourly_features(F.load_crypto(s), "UTC", None if s == "BTC" else btc); data[s] = (f, tg, vol, 0.0013, 8760)
gd = F.load_gold_hourly(); f, tg, vol = F.hourly_features(gd, F.gold.ET)
data["GOLD"] = (f, tg, vol, float((0.225 / gd["c"]).median()), 5980)
f, tg, vol = F.spy_features(); data["SPY"] = (f, tg, vol, 0.0002, 252)
rows = []
for (mk, hz), g in trn[trn.bh_pass].groupby(["market", "horizon"]):
    f, tg, vol, cost, ppy0 = data[mk]
    h = int(hz) if str(hz).isdigit() else hz
    step = h if isinstance(h, int) else 1; ppy = ppy0 / step
    surv = [(r.var, np.sign(r.stat)) for r in g.itertuples()]
    o, _ = F.build_and_test(mk, f, tg[h], vol, surv, step, 0.0, ppy)
    gross_hold = o["hold_annret"]; turn = o["turnover_per_yr"]
    rows.append(dict(market=mk, horizon=hz, gross_sharpe_hold=o["hold_sharpe"], gross_ret_hold=gross_hold,
                     turnover=turn, breakeven_cost_bps=1e4 * gross_hold / turn if turn > 0 else np.nan,
                     actual_cost_bps=1e4 * cost))
df = pd.DataFrame(rows).sort_values("gross_sharpe_hold", ascending=False)
df["cost_multiple_needed"] = df.actual_cost_bps / df.breakeven_cost_bps
df.to_csv(os.path.join(F.OUT, "feature_breakeven.csv"), index=False)
print(df.round(2).to_string(index=False))
