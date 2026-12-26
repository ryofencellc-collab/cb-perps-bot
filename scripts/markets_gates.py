"""Apples to apples: frozen gold gate families on markets with the same session structure (silver, copper,
WTI, Brent, S&P 500, Nasdaq; Dukascopy 1-minute, 2015-2026). Nothing re-optimized: each gate condition is the
market's own 2015-2022 top-third cutoff, as in gold. Futures-style costs per side in basis points of price,
plus one more side of slippage on stop exits."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bot import gold
from scripts.gold_gates2 import build
from scripts.direction_macro import fred
ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "reports")
MK = {"xagusd": ("silver", 2.5), "coppercmdusd": ("copper", 2.5), "lightcmdusd": ("WTI crude", 2.0),
      "brentcmdusd": ("Brent crude", 2.0), "usa500idxusd": ("S&P 500", 1.0), "usatechidxusd": ("Nasdaq 100", 1.0),
      "xauusd": ("gold (reference)", 1.25)}

def main(only=None):
    didx = pd.date_range("2014-01-01", "2026-12-31")
    dollar = fred("DTWEXBGS", didx); ry = fred("DGS10", didx) - fred("T5YIE", didx); vix = fred("VIXCLS", didx)
    macro = {"dollar_change_1m_with": np.log(dollar / dollar.shift(30)), "real_yield_change_1m_with": ry - ry.shift(30),
             "vix": vix, "vix_change_1w": np.log(vix / vix.shift(7))}
    rows = []
    for inst, (name, bps) in MK.items():
        if only and inst not in only:
            continue
        d = os.path.join(ROOT, "mkt") if inst != "xauusd" else gold.DATA_DIR
        try:
            m1 = gold.load_m1(d, f"{inst}_m1_*.csv.gz")
        except FileNotFoundError:
            print("missing", inst); continue
        lab = gold.Lab(m1); et = lab.et
        skey = (et - pd.Timedelta(hours=18)).normalize()
        hi = pd.Series(lab.mh, index=skey).groupby(level=0).max(); lo = pd.Series(lab.ml, index=skey).groupby(level=0).min()
        atr = (hi - lo).rolling(14).mean().shift(1)
        for stop, fam in ((0, "A"), (1, "B")):
            F = build(lab, 15, stop, atr, hi.shift(1), lo.shift(1), macro)
            stp = np.isin(F.outcome, (-1, 2))
            gold_cost = (gold.ENTRY_SLIP + gold.COMMISSION + gold.STOP_SLIP * stp) / F.risk
            F["R"] = F.R + gold_cost - (2 + stp) * bps / 1e4 * F.entry / F.risk
            tr = np.asarray(pd.DatetimeIndex(F.time) < "2023-01-01")
            q = lambda c: np.nanquantile(F[c].to_numpy(float)[tr], 2 / 3)
            if fam == "A":
                g = (F.hour >= 16.2) & (F.risk_bps >= q("risk_bps")) & (F.risk_atr >= q("risk_atr"))
            else:
                g = (F.atr_bps >= q("atr_bps")) & (F.inv_volume_ratio >= q("inv_volume_ratio")) & (F.r1h_with >= q("r1h_with"))
            for label, mask in (("all setups", np.ones(len(F), bool)), (f"gate {fam}", g.to_numpy())):
                x = F[mask]; t = tr[mask]
                by = x.groupby(x.time.dt.year).R.sum()
                gross = x.R + (2 + np.isin(x.outcome, (-1, 2))) * bps / 1e4 * x.entry / x.risk
                rows.append(dict(market=name, family=fam, set=label, trades=len(x), longs=round((x.dir == 1).mean(), 2),
                                 avgR_2015_2022=x.R[t].mean(), avgR_2023_2026=x.R[~t].mean(), avgR_all=x.R.mean(),
                                 before_costs=gross.mean(), positive_years=f"{(by > 0).sum()}/{len(by)}"))
        print(name, "done", flush=True)
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "markets_gates.csv"), index=False)
    pd.set_option("display.width", 220); print(R.round(3).to_string(index=False))

if __name__ == "__main__":
    main(sys.argv[1:] or None)
