"""Full research sweep. Usage: python scripts/lab_run.py [--holdout NAME ...]

Research period: everything before HOLDOUT_START. The last 365 days are never used for
selection; finalists are scored on it exactly once with --holdout.
Every configuration tried is logged to reports/lab_trials.csv (the trial count feeds the
deflated Sharpe ratio, which penalizes us for testing many things)."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bot import config as C  # noqa: E402
from bot import lab as L  # noqa: E402
from bot.data import load  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CS = {"BTC": 0.01, "ETH": 0.10, "SOL": 5.0, "XRP": 500.0}
PRODUCT = {"BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD", "XRP": "XRP-USD"}
UNIVERSES = {"BE": ["BTC", "ETH"], "BESX": ["BTC", "ETH", "SOL", "XRP"]}
WARMUP_DAYS = 220

DATA = {s: load(PRODUCT[s], 4000) for s in CS}
END = min(df.index[-1] for df in DATA.values())
HOLDOUT_START = pd.Timestamp("2025-12-19 20:00", tz="UTC")  # fixed by pre-registration
DAILY = {s: L.daily(df) for s, df in DATA.items()}


def base_signal(kind, params, sym):
    df, d = DATA[sym], DAILY[sym]
    if kind == "tsmom":
        return L.s_tsmom(df, d, **params)
    if kind == "tsmom_ens":
        return L.s_tsmom_ens(df, d, **params)
    if kind == "ewmac":
        return L.s_ewmac(df, d, **params)
    if kind == "ma_ens":
        return L.s_ma_ens(df, d, **params)
    if kind == "donchian6h":
        return L.s_donchian_6h(df, d, **params)
    if kind == "long":
        return pd.Series(1.0, index=df.index)
    raise ValueError(kind)


_cache = {}


def signal(cfg, sym):
    key = json.dumps([cfg, sym], sort_keys=True)
    if key in _cache:
        return _cache[key]
    s = base_signal(cfg["kind"], cfg.get("params", {}), sym)
    for ov in cfg.get("overlays", []):
        if ov[0] == "long_bias":
            s = L.o_long_bias(s, ov[1])
        elif ov[0] == "long_only":
            s = s.clip(lower=0)
        elif ov[0] == "atr_stop":
            s = L.o_atr_stop(DATA[sym], s, ov[1])
        elif ov[0] == "btc_agree" and sym != "BTC":
            ref_cfg = {k: v for k, v in cfg.items() if k != "overlays"}
            s = L.o_agree(s, signal(ref_cfg, "BTC"))
    _cache[key] = s
    return s


def run_portfolio(cfg, universe, start, end, cost_mult=1.0, eq0=C.START_EQUITY):
    legs = UNIVERSES[universe]
    share = eq0 / len(legs)
    curves, segs, to = [], [], 0.0
    for sym in legs:
        df = DATA[sym]
        m = (df.index >= start) & (df.index < end)
        sub = df[m]
        sig = signal(cfg, sym)[m]
        decide = L.daily_decide(sub.index) if cfg.get("decide", "daily") == "daily" else None
        eq, sg, t = L.simulate(sub, sig, CS[sym], share, cost_mult=cost_mult,
                               target_vol=cfg.get("vol", C.TARGET_ANNUAL_VOL), band=cfg.get("band", 0.5),
                               decide=decide)
        curves.append(eq)
        segs.append(sg)
        to += t
    idx = curves[0].index
    for c in curves[1:]:
        idx = idx.union(c.index)
    eq = sum(c.reindex(idx).ffill().fillna(share) for c in curves)
    return eq, np.concatenate(segs), to


def universe_start(universe):
    return max(DATA[s].index[0] for s in UNIVERSES[universe]) + pd.Timedelta(days=WARMUP_DAYS)


def fold_share(eq, days=182):
    d = eq.resample("1D").last().dropna()
    chunks = [d.iloc[i:i + days] for i in range(0, len(d), days)]
    f = [c.iloc[-1] / c.iloc[0] - 1 for c in chunks if len(c) > days // 2]
    return float(np.mean([x > 0 for x in f])), len(f)


def configs():
    out = []
    for vol in (0.25, 0.40):
        for band in (0.5, 1.0):
            common = {"vol": vol, "band": band}
            out.append({"kind": "long", **common})
            for lb in (7, 14, 30, 60, 90):
                out.append({"kind": "tsmom", "params": {"lookback_days": lb}, **common})
            out.append({"kind": "tsmom_ens", **common})
            out.append({"kind": "tsmom_ens", "params": {"horizons": [30, 60, 90, 180, 365]}, **common})
            for sp in ("slow", "fast", "all"):
                out.append({"kind": "ewmac", "params": {"speed": sp}, **common})
            out.append({"kind": "ma_ens", **common})
            for n in (20, 40, 80, 160):
                out.append({"kind": "donchian6h", "params": {"n": n}, **common})
    # overlays on the families most supported by the literature
    bases = [{"kind": "tsmom_ens"}, {"kind": "ewmac", "params": {"speed": "slow"}},
             {"kind": "ewmac", "params": {"speed": "all"}}, {"kind": "ma_ens"},
             {"kind": "donchian6h", "params": {"n": 80}}]
    for b in bases:
        for vol in (0.25, 0.40):
            for ovs in ([["long_bias", 0.3]], [["long_only"]], [["atr_stop", 2.5]],
                        [["long_bias", 0.3], ["atr_stop", 2.5]], [["btc_agree"]],
                        [["btc_agree"], ["long_bias", 0.3]]):
                out.append({**b, "vol": vol, "band": 1.0, "overlays": ovs})
    return out


def label(cfg):
    p = ",".join(f"{v}" for v in cfg.get("params", {}).values())
    o = "+".join(o[0] + (f"{o[1]}" if len(o) > 1 else "") for o in cfg.get("overlays", []))
    return f"{cfg['kind']}({p}) v{cfg.get('vol')} b{cfg.get('band')}" + (f" [{o}]" if o else "")


def sweep():
    rows = []
    t0 = time.time()
    for universe in UNIVERSES:
        start = universe_start(universe)
        for cfg in configs():
            eq, segs, to = run_portfolio(cfg, universe, start, HOLDOUT_START)
            m = L.metrics(eq, segs, to)
            m["pos_folds"], m["folds"] = fold_share(eq)
            st, _, _ = run_portfolio(cfg, universe, start, HOLDOUT_START, cost_mult=2.0)
            m["ret_2x_cost"] = float(st.iloc[-1] / st.iloc[0] - 1)
            rows.append({"universe": universe, "label": label(cfg), "cfg": json.dumps(cfg), **m})
        print(universe, "done", round(time.time() - t0), "s", flush=True)
    df = pd.DataFrame(rows)
    n = len(df)
    sr_std = df.sharpe.std()
    df["dsr"] = [L.deflated_sharpe(r.sharpe, n, sr_std, r.days, r.skew, r.kurt) for r in df.itertuples()]
    g = C.GATE
    df["gate"] = ((df.trades >= g["min_trades"]) & (df.profit_factor >= g["min_profit_factor"]) &
                  (df.sharpe >= g["min_sharpe"]) & (df.max_drawdown <= g["max_drawdown"]) &
                  (df.pos_folds >= g["min_positive_fold_share"]) & (df.ret_2x_cost > 0) & (df.dsr >= 0.95))
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    df.sort_values("sharpe", ascending=False).to_csv(os.path.join(ROOT, "reports", "lab_trials.csv"), index=False)
    return df


if __name__ == "__main__":
    print("research period ends", HOLDOUT_START, "| holdout to", END)
    df = sweep()
    cols = ["universe", "label", "cagr", "sharpe", "max_drawdown", "profit_factor", "trades", "pos_folds",
            "ret_2x_cost", "turnover_x", "dsr", "gate"]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print(df.sort_values("sharpe", ascending=False)[cols].head(40).round(3).to_string(index=False))
    print("trials:", len(df), "passing gate:", int(df.gate.sum()))
