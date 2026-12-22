"""Frankenstein = the best training-median choice for every component; plus the top single training
variant. Each is run once on the 2023-2026 holdout. Pass bar from reports/gold_prereg.md."""
import os, sys, math
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold
from scripts import gold_lab as G

OUT = os.path.join(os.path.dirname(__file__), "..", "reports")
df = pd.read_csv(os.path.join(OUT, "gold_variants.csv"))
df = df[df.tr_trades >= 200]
inv = {v: k for k, v in G.STOPS.items()}; tinv = {v: k for k, v in G.TRENDS.items()}
pick = {}
for k in ["session", "tf", "stop", "window", "trend", "rr", "be", "minrisk"]:
    pick[k] = df.groupby(k)["tr_avgR"].median().idxmax()
FRANK = dict(pick, stop=inv[pick["stop"]], trend=tinv[pick["trend"]])
FRANK["tf"] = int(FRANK["tf"]); FRANK["window"] = int(FRANK["window"])
top = df.sort_values("tr_t", ascending=False).iloc[0]
BEST = dict(session=top.session, tf=int(top.tf), stop=inv[top.stop], window=int(top.window),
            trend=tinv[top.trend], rr=float(top.rr), be=float(top.be), minrisk=float(top.minrisk))

def passes(s, by):
    return bool(s.get("avgR", -1) > 0.05 and s.get("pf", 0) > 1.15 and (by > 0).sum() >= 3)

lab = gold.Lab(gold.load_m1())
rows = []
for name, cfg in [("frankenstein", FRANK), ("best_single_train", BEST), ("reddit_baseline", G.BASELINE)]:
    tr = G.run_one(lab, cfg); a, h = G.split(tr)
    by = h.groupby(pd.DatetimeIndex(h.entry_time).year)["R"].sum()
    sa, sh = gold.stats(a), gold.stats(h)
    rows.append({"name": name, "cfg": str(cfg), **{f"train_{k}": v for k, v in sa.items() if k in ("trades","win","avgR","pf","t")},
                 **{f"hold_{k}": v for k, v in sh.items() if k in ("trades","win","avgR","pf","t","maxddR")},
                 **{f"hold_{y}": v for y, v in by.items()}, "pass": passes(sh, by)})
    tr.to_csv(os.path.join(OUT, f"gold_{name}_trades.csv"), index=False)
res = pd.DataFrame(rows); res.to_csv(os.path.join(OUT, "gold_frankenstein.csv"), index=False)
pd.set_option("display.width", 250)
print(res.drop(columns="cfg").round(3).to_string()); print(res[["name","cfg"]].to_string())
