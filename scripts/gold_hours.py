"""Gold time-of-day: mean 1h return by ET hour. Hours chosen on 2015-2022 (|t|>3), tested on 2023-2026.
Strategy: hold +1 in chosen up-hours, -1 in chosen down-hours, flat otherwise. Costs per side in points."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts import feature_screen as F
OUT = F.OUT
gd = F.load_gold_hourly()
r = np.log(gd["c"]).diff()
r = r[(r.index.to_series().diff() == pd.Timedelta("1h"))]  # skip weekend jumps
et = r.index.tz_convert(F.gold.ET); hr = et.hour
tr = r.index < F.SPLIT
tab = []
for h in range(24):
    for part, m in [("train", tr), ("hold", ~tr)]:
        x = r[(hr == h) & m]
        tab.append(dict(hour=h, part=part, mean_bps=x.mean() * 1e4, t=x.mean() / x.std() * np.sqrt(len(x)), n=len(x)))
t = pd.DataFrame(tab).pivot(index="hour", columns="part", values=["mean_bps", "t"])
t.columns = [f"{a}_{b}" for a, b in t.columns]
t.to_csv(os.path.join(OUT, "gold_hours.csv"))
print(t.round(2).to_string())
pick = t[abs(t.t_train) > 3]
sign = np.sign(pick.mean_bps_train)
print("\nchosen hours (train only):", dict(sign.astype(int)))
pos = pd.Series(hr, index=r.index).map(sign).fillna(0)
price = gd["c"].reindex(r.index)
def run(cost_pts_side, label):
    c = cost_pts_side / price
    trades = pos.diff().abs().fillna(pos.abs())
    net = pos * r - trades * c
    out = {"cost": label}
    for part, m in [("train", tr), ("hold", ~tr)]:
        x = net[m]; out[f"{part}_ann%"] = x.mean() * 5980 * 100; out[f"{part}_sharpe"] = x.mean() / x.std() * np.sqrt(5980)
    by = net[~tr].groupby(net[~tr].index.year).sum() * 100
    out.update({f"{y}%": v for y, v in by.items()}); out["trades_per_yr"] = trades.sum() / 12
    return out
res = pd.DataFrame([run(0.0, "none"), run(0.125, "GC ~0.25 pts round trip"), run(0.225, "MGC 0.45 pts round trip"),
                    run(0.40, "pessimistic 0.8 pts")])
res.to_csv(os.path.join(OUT, "gold_hours_strategy.csv"), index=False)
pd.set_option("display.width", 220); print(res.round(2).to_string(index=False))
