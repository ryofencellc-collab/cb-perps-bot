"""Gold gate families A+B: GC vs MGC costs, and risk management layers on the combined trades.
GC costs: 0.1 entry slippage + $4.32/100oz commission (0.0432) + 0.1 extra on stop exits.
Layers: (1) one loss per night then stop, (2) size by inverse 14-day range (calmer = bigger), capped 2x,
(3) both. Results in R per trade at 1R = base risk."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold
from scripts.gold_gates2 import build
from scripts.direction_macro import fred
OUT = os.path.join(os.path.dirname(__file__), "..", "reports")
lab = gold.Lab(gold.load_m1()); et = lab.et
skey = (et - pd.Timedelta(hours=18)).normalize()
hi = pd.Series(lab.mh, index=skey).groupby(level=0).max(); lo = pd.Series(lab.ml, index=skey).groupby(level=0).min()
atr = (hi - lo).rolling(14).mean().shift(1)
didx = pd.date_range("2014-01-01", "2026-12-31")
dollar = fred("DTWEXBGS", didx); ry = fred("DGS10", didx) - fred("T5YIE", didx); vix = fred("VIXCLS", didx)
macro = {"dollar_change_1m_with": np.log(dollar / dollar.shift(30)), "real_yield_change_1m_with": ry - ry.shift(30),
         "vix": vix, "vix_change_1w": np.log(vix / vix.shift(7))}
FA = build(lab, 15, 0, atr, hi.shift(1), lo.shift(1), macro); FB = build(lab, 15, 1, atr, hi.shift(1), lo.shift(1), macro)
A = FA[(FA.hour >= 16.2) & (FA.risk_bps >= 19.4) & (FA.risk_atr >= 0.152)].assign(fam="A")
B = FB[(FB.atr_bps >= 140) & (FB.inv_volume_ratio >= 1.33) & (FB.r1h_with >= 0.079)].assign(fam="B")
C = pd.concat([A, B]).drop_duplicates(["time", "session"]).sort_values("time").reset_index(drop=True)
stop = np.isin(C.outcome, (-1, 2))
C["R_mgc"] = C.R
C["R_gc"] = C.R + ((gold.ENTRY_SLIP + gold.COMMISSION + gold.STOP_SLIP * stop) - (0.1 + 0.0432 + 0.1 * stop)) / C.risk
night = (C.time - pd.Timedelta(hours=18)).dt.normalize()
def one_loss(r):
    """Skip a trade only if a LOSS from the same night had already CLOSED before it entered."""
    out = r.copy()
    closed_losses = {}   # night -> list of exit times of losing trades
    taken = []
    for i in range(len(C)):
        n = night.iloc[i]; t_in = C.time.iloc[i]
        if any(x < t_in for x in closed_losses.get(n, [])):
            out.iloc[i] = np.nan; continue
        if r.iloc[i] < 0:
            closed_losses.setdefault(n, []).append(C.exit_time.iloc[i])
    return out
size = (C.atr_bps.median() / C.atr_bps).clip(upper=2.0)
rows = []
for cost in ("R_mgc", "R_gc"):
    r = C[cost]
    for name, x in (("no layer", r), ("stop after 1 loss per night", one_loss(r)),
                    ("size by calm (inverse range)", r * size), ("both", one_loss(r) * size)):
        x = x.dropna(); t = C.time[x.index]
        eq = x.cumsum(); by = x.groupby(t.dt.year).sum()
        rows.append(dict(costs=cost[2:].upper(), layer=name, trades=len(x), avgR=x.mean(), totalR=x.sum(),
                         train_avgR=x[t < "2023-01-01"].mean(), hold_avgR=x[t >= "2023-01-01"].mean(),
                         maxdd=(eq.cummax() - eq).max(), ret_per_dd=x.sum() / (eq.cummax() - eq).max(),
                         pos_years=f"{(by > 0).sum()}/{len(by)}"))
D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, "gold_gate_risk.csv"), index=False)
pd.set_option("display.width", 220); print(D.round(3).to_string(index=False))
