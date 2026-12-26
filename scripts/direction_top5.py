"""Looser follow-up: top 5 training variables (by |t|, early years only) per market/horizon -> timing test."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts import direction as D
T = pd.read_csv(os.path.join(D.OUT, "direction_screen.csv"))
data = {}
for name, fn in (("SPY", D.stock_features), ("BTC", D.crypto_features)):
    f, tg, price, buckets, split = fn(); data[name] = (f, tg, price, split)
res = []
for (mk, hz), g in T.groupby(["market", "horizon"]):
    g = g.reindex(g.t.abs().sort_values(ascending=False).index).head(5)
    f, tg, price, split = data[mk]; y, step = tg[hz]
    tb = D.timing(f, y, price, [(r.variable, np.sign(r.link)) for r in g.itertuples()], step, split,
                  0.0002 if mk == "SPY" else 0.0013)
    tb["market"] = mk; tb["horizon"] = hz; tb["vars"] = ", ".join(g.variable)
    res.append(tb)
TT = pd.concat(res); TT.to_csv(os.path.join(D.OUT, "direction_timing_top5.csv"))
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90)
x = TT.reset_index().rename(columns={"level_0": "rule", "level_1": "period"})
print(x[x.period == "hold"].round(3).to_string(index=False))
