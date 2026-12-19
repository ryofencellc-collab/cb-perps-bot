"""One trading cycle. Run hourly (GitHub Actions cron for paper; Railway later for live).

PAPER (default): simulated fills at the latest price with the same costs as the backtest,
state kept in paper/state.json and paper/trades.csv.

LIVE: only if ALL are true
  - env LIVE_TRADING == "yes"
  - reports/gate.json has at least one passed strategy
  - paper/state.json shows >= 30 days of paper trading, positive return, drawdown under the gate
  - Coinbase API keys are set
"""
import csv
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

from bot import config as C
from bot.backtest import size_contracts
from bot.data import recent
from bot.strategies import STRATEGIES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = os.path.join(ROOT, "paper", "state.json")
TRADES = os.path.join(ROOT, "paper", "trades.csv")
LOG = os.path.join(ROOT, "paper", "log.csv")


def now():
    return datetime.now(timezone.utc)


def load_gate(paper=False):
    """Strategies cleared to trade. Live: full gate passes only.
    Paper: also strategies on probation (config.PAPER_PROBATION)."""
    p = os.path.join(ROOT, "reports", "gate.json")
    if not os.path.exists(p):
        return []
    g = json.load(open(p))
    passed = list(g.get("passed", []))
    if paper and not passed:
        for name in C.PAPER_PROBATION:
            cand = g.get("candidates", {}).get(name)
            if cand:
                passed += [{"market": sym, "strategy": name, "params": prm, "probation": True,
                            "metrics": {"sharpe": cand["sharpe"]}} for sym, prm in cand["params"].items() if prm]
    best = {}
    for s in passed:  # one strategy per market: highest Sharpe
        if s["market"] not in best or s["metrics"]["sharpe"] > best[s["market"]]["metrics"]["sharpe"]:
            best[s["market"]] = s
    return list(best.values())


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    t = now().isoformat()
    return {"started": t, "last_run": t, "cash": C.START_EQUITY, "peak": C.START_EQUITY,
            "day": t[:10], "day_start_equity": C.START_EQUITY, "halted": False, "positions": {}}


def target_contracts(df, strat, equity_slice, contract_size):
    fn, _ = STRATEGIES[strat["strategy"]]
    direction = float(fn(df, **strat["params"]).iloc[-1])
    vol = df.close.pct_change().rolling(24 * 14).std().iloc[-1] * np.sqrt(8760)
    return size_contracts(direction, equity_slice, float(df.close.iloc[-1]), contract_size, vol)


def append_csv(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def paper_cycle():
    strats = load_gate(paper=True)
    st = load_state()
    t = now()
    if not strats:
        print("No strategy has passed the gate. Paper trader idle.")
        st["last_run"] = t.isoformat()
        json.dump(st, open(STATE, "w"), indent=2)
        return
    side_cost = C.FEE_PER_SIDE + C.SLIPPAGE_PER_SIDE
    hours = max((t - datetime.fromisoformat(st["last_run"])).total_seconds() / 3600, 0)
    prices, dfs = {}, {}
    for s in strats:
        mk = C.MARKETS[s["market"]]
        dfs[s["market"]] = recent(mk["spot_product"], 24 * 30)
        prices[s["market"]] = float(dfs[s["market"]].close.iloc[-1])

    # funding since last run, then mark to market
    for m, p in st["positions"].items():
        cs = C.MARKETS[m]["contract_size"]
        st["cash"] -= abs(p["contracts"]) * cs * prices.get(m, p["entry_px"]) * C.FUNDING_APR / 8760 * hours
    equity = st["cash"] + sum(p["contracts"] * C.MARKETS[m]["contract_size"] * (prices.get(m, p["entry_px"]) - p["entry_px"])
                              for m, p in st["positions"].items())
    if t.isoformat()[:10] != st["day"]:
        st["day"], st["day_start_equity"] = t.isoformat()[:10], equity
    st["peak"] = max(st["peak"], equity)
    if equity <= st["peak"] * (1 - C.TOTAL_DRAWDOWN_HALT):
        st["halted"] = True
    flatten = st["halted"] or equity <= st["day_start_equity"] * (1 - C.DAILY_LOSS_HALT)

    slice_eq = equity / len(strats)
    for s in strats:
        m = s["market"]
        cs, px = C.MARKETS[m]["contract_size"], prices[m]
        tgt = 0 if flatten else target_contracts(dfs[m], s, slice_eq, cs)
        pos = st["positions"].get(m, {"contracts": 0, "entry_px": px})
        if np.sign(tgt) == np.sign(pos["contracts"]):
            continue  # only trade on direction changes, same as the backtest
        realized = pos["contracts"] * cs * (px - pos["entry_px"])
        cost = abs(tgt - pos["contracts"]) * cs * px * side_cost
        st["cash"] += realized - cost
        append_csv(TRADES, {"time": t.isoformat(), "market": m, "strategy": s["strategy"], "from": pos["contracts"],
                            "to": tgt, "price": px, "realized": round(realized, 2), "cost": round(cost, 2)})
        st["positions"][m] = {"contracts": tgt, "entry_px": px}
    equity = st["cash"] + sum(p["contracts"] * C.MARKETS[m]["contract_size"] * (prices[m] - p["entry_px"])
                              for m, p in st["positions"].items() if m in prices)
    st["last_run"] = t.isoformat()
    append_csv(LOG, {"time": t.isoformat(), "equity": round(equity, 2), "halted": st["halted"],
                     "positions": json.dumps({m: p["contracts"] for m, p in st["positions"].items()})})
    json.dump(st, open(STATE, "w"), indent=2)
    print(f"Paper equity ${equity:.2f}")


def paper_verdict():
    """Has paper trading earned the right to go live?"""
    if not os.path.exists(LOG):
        return False, "no paper history"
    import pandas as pd
    log = pd.read_csv(LOG, parse_dates=["time"])
    days = (log.time.iloc[-1] - log.time.iloc[0]).days
    eq = log.equity
    dd = float((1 - eq / eq.cummax()).max())
    ok = days >= 30 and eq.iloc[-1] > C.START_EQUITY and dd <= C.GATE["max_drawdown"]
    return ok, f"{days} days, equity ${eq.iloc[-1]:.2f}, max DD {dd:.1%}"


def live_cycle():
    ok, why = paper_verdict()
    if not load_gate() or not ok:
        sys.exit(f"Refusing to trade live: gate/paper not passed ({why})")
    from bot.live import run_live  # imported only when live, needs coinbase-advanced-py + keys
    run_live(load_gate())


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "paper"), exist_ok=True)
    if os.environ.get("LIVE_TRADING") == "yes":
        live_cycle()
    else:
        paper_cycle()
