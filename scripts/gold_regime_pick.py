"""Pick from training only, run once on holdout. See reports/gold_regime_prereg.md."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold
from scripts import gold_lab as G
from scripts.gold_regime import switches

OUT = os.path.join(os.path.dirname(__file__), "..", "reports")
df = pd.read_csv(os.path.join(OUT, "gold_regime_all.csv.gz"))
pd.set_option("display.width", 250)

# how much does each switch help on training, across all variants?
base = df[df.switch == "none"].set_index("variant")["tr_avgR"]
d = df.copy(); d["gain"] = d["tr_avgR"] - d["variant"].map(base)
eff = d.groupby("switch").agg(med_gain=("gain", "median"), share_helped=("gain", lambda g: (g > 0).mean()),
                              med_trades=("tr_n", "median"), pos_share=("tr_avgR", lambda x: (x > 0).mean()))
eff.to_csv(os.path.join(OUT, "gold_regime_switch_effects.csv"))
print(eff.sort_values("med_gain", ascending=False).round(3).to_string())

ok = df[df.tr_n >= 150].sort_values("tr_t", ascending=False)
print("\nTop 10 on training (2015-2022):")
cols = ["session","tf","stop","window","trend","rr","be","minrisk","switch","tr_n","tr_win","tr_avgR","tr_pf","tr_t","tr_posyrs"]
print(ok[cols].head(10).round(3).to_string())
n_eff = len(ok)
print(f"\ncombos >=150 trades: {n_eff:,}; noise-only best t ~ {np.sqrt(2*np.log(n_eff)):.2f} if independent")

# Pick 1 and Pick 2 (top 10 distinct base variants), one holdout run
top = ok.drop_duplicates("variant").head(10)
lab = gold.Lab(gold.load_m1())
inv = {v: k for k, v in G.STOPS.items()}
port = []
for i, r in enumerate(top.itertuples()):
    cfg = dict(session=r.session, tf=int(r.tf), stop=int(r.stop) if str(r.stop).isdigit() else inv.get(r.stop, r.stop),
               window=int(r.window), trend=int(r.trend), rr=float(r.rr), be=float(r.be), minrisk=float(r.minrisk))
    tr = G.run_one(lab, cfg)
    m = switches(tr)[r.switch]
    t = tr[m].copy(); t["pick"] = i
    port.append(t)
P = pd.concat(port)
P = P[pd.DatetimeIndex(P.entry_time) >= "2023-01-01"]
def rep(x, name):
    by = x.groupby(pd.DatetimeIndex(x.entry_time).year)["R"].sum()
    s = gold.stats(x.sort_values("entry_time"))
    passed = s.get("avgR", -1) > 0.05 and s.get("pf", 0) > 1.15 and (by > 0).sum() >= 3
    return {"name": name, "trades": s["trades"], "win": s["win"], "avgR": s["avgR"], "pf": s["pf"],
            **{int(k): v for k, v in by.items()}, "pass": passed}
res = pd.DataFrame([rep(P[P.pick == 0], "pick1_top_train"), rep(P, "pick2_top10_portfolio")])
res.to_csv(os.path.join(OUT, "gold_regime_holdout.csv"), index=False)
print("\nHOLDOUT 2023-2026:"); print(res.round(3).to_string())
