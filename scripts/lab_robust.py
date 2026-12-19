"""Robustness checks on a shortlist (research period only; holdout untouched)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import lab_run as R
from bot import lab as L

SHORTLIST = {
    "C1 tsmom_ens btc_agree long_bias": {"kind": "tsmom_ens", "vol": 0.25, "band": 1.0, "overlays": [["btc_agree"], ["long_bias", 0.3]]},
    "C2 ma_ens long_only": {"kind": "ma_ens", "vol": 0.25, "band": 1.0, "overlays": [["long_only"]]},
    "C3 ewmac_all btc_agree long_bias": {"kind": "ewmac", "params": {"speed": "all"}, "vol": 0.25, "band": 1.0, "overlays": [["btc_agree"], ["long_bias", 0.3]]},
    "C4 tsmom_ens long_only": {"kind": "tsmom_ens", "vol": 0.25, "band": 1.0, "overlays": [["long_only"]]},
}


def blend_signal(cfgs, sym):
    return sum(R.signal(c, sym) for c in cfgs) / len(cfgs)


def run(cfg, universe="BE", start=None, end=None, **kw):
    start = start or R.universe_start(universe)
    end = end or R.HOLDOUT_START
    return R.run_portfolio(cfg, universe, start, end, **kw)


def yearly(eq):
    y = eq.resample("YE").last()
    y = pd.concat([eq.iloc[:1], y])
    return (y.pct_change().dropna() * 100).round(0)


def summary(eq, segs, to):
    m = L.metrics(eq, segs, to)
    return {k: round(m[k], 3) for k in ("cagr", "sharpe", "max_drawdown", "profit_factor", "trades", "turnover_x")}


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    # register blend as a pseudo-kind
    _orig = R.base_signal
    def base_signal(kind, params, sym):
        if kind == "blend":
            return blend_signal(params["cfgs"], sym)
        return _orig(kind, params, sym)
    R.base_signal = base_signal
    SHORTLIST["C5 blend C1+C2+C3"] = {"kind": "blend", "params": {"cfgs": [SHORTLIST[k] for k in list(SHORTLIST)[:3]]}, "vol": 0.25, "band": 1.0}

    rows, years = [], {}
    for name, cfg in SHORTLIST.items():
        base = summary(*run(cfg))
        eq, _, _ = run(cfg)
        years[name] = yearly(eq)
        tests = {"base": base}
        tests["cost x3"] = summary(*run(cfg, cost_mult=3.0))
        for vol in (0.20, 0.30):
            tests[f"vol {vol}"] = summary(*run({**cfg, "vol": vol}))
        for band in (0.75, 1.5):
            tests[f"band {band}"] = summary(*run({**cfg, "band": band}))
        if any(o[0] == "long_bias" for o in cfg.get("overlays", [])):
            for lb in (0.15, 0.5):
                ov = [[o[0], lb] if o[0] == "long_bias" else o for o in cfg["overlays"]]
                tests[f"short wt {lb}"] = summary(*run({**cfg, "overlays": ov}))
        # rebalance at 12:00 UTC instead of 00:00
        orig = L.daily_decide
        L.daily_decide = lambda idx: np.asarray(idx.hour == 12)
        R._cache.clear()
        tests["rebal 12UTC"] = summary(*run(cfg))
        L.daily_decide = orig
        R._cache.clear()
        # single assets with full $1000
        for sym in ("BTC", "ETH"):
            R.UNIVERSES[sym] = [sym]
            tests[f"{sym} only"] = summary(*run(cfg, universe=sym, start=R.universe_start("BE")))
        # 4-coin universe
        tests["BESX"] = summary(*run(cfg, universe="BESX"))
        for t, m in tests.items():
            rows.append({"strategy": name, "test": t, **m})
    out = pd.DataFrame(rows)
    out.to_csv("reports/lab_robust.csv", index=False)
    print(out.to_string(index=False))
    print()
    print(pd.DataFrame(years).T.to_string())
