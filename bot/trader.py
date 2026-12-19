"""One trading cycle for strategy C5. Runs hourly; trades only on the first run of each UTC day
(exactly like the backtest), and marks to market / accrues funding every run.

PAPER (default): simulated fills at the latest price with the backtest's costs. State in paper/.
LIVE: only if env LIVE_TRADING == "yes", reports/approved.json approves C5, and paper/log.csv
shows >= 30 days of paper trading without breaching the drawdown limit. See bot/live.py.
"""
import csv
import json
import os
import sys
from datetime import datetime, timezone

import pandas as pd

from bot import c5
from bot import config as C
from bot.data import fetch_candles, floor_daily_index

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROFILE = "normal"
STATE = os.path.join(ROOT, "paper", "state.json")
TRADES = os.path.join(ROOT, "paper", "trades.csv")
LOG = os.path.join(ROOT, "paper", "log.csv")


def use_profile(name):
    """normal keeps paper/ (history continuity); other risk profiles live in paper/<name>/."""
    global PROFILE, STATE, TRADES, LOG
    PROFILE = name
    base = os.path.join(ROOT, "paper") if name == "normal" else os.path.join(ROOT, "paper", name)
    os.makedirs(base, exist_ok=True)
    STATE, TRADES, LOG = (os.path.join(base, f) for f in ("state.json", "trades.csv", "log.csv"))
APPROVED = os.path.join(ROOT, "reports", "approved.json")


def now():
    return datetime.now(timezone.utc)


def approved():
    if not os.path.exists(APPROVED):
        return None
    a = json.load(open(APPROVED))
    return a if a.get("strategy") == "C5" and a.get("approved") else None


def markets():
    return {s: c5.ALL_MARKETS[s] for s in c5.PROFILES[PROFILE][1]}


def market_data(t, syms=None):
    """Completed daily candles (~420 days) and 32 days of hourly closes per market."""
    daily, hourly = {}, {}
    for sym in syms or list(markets()):
        mk = c5.ALL_MARKETS[sym]
        d = floor_daily_index(fetch_candles(mk["product"], 420, granularity=86400))
        daily[sym] = c5.completed_daily(d, t)
        hourly[sym] = fetch_candles(mk["product"], 32).close
    return daily, hourly


def plan(daily, hourly, equity_by_sym, positions):
    sigs = c5.signals(daily)
    out = {}
    for sym, mk in markets().items():
        px = float(hourly[sym].iloc[-1])
        vol = c5.realized_vol(hourly[sym])
        sig = float(sigs[sym].iloc[-1])
        cur = positions.get(sym, 0)
        tgt = c5.target_contracts(sig, equity_by_sym[sym], px, mk["contract_size"], vol, c5.PROFILES[PROFILE][0],
                                     c5.PROFILES[PROFILE][3])
        out[sym] = {"signal": round(sig, 4), "vol": round(vol, 4), "price": px, "current": cur, "target": tgt,
                    "trade": c5.should_trade(cur, tgt), "signal_day": str(daily[sym].index[-1].date())}
    return out


def new_state():
    vol, syms, start, _ = c5.PROFILES[PROFILE]
    share = start / len(syms)
    t = now().isoformat()
    return {"strategy": "C5", "profile": PROFILE, "vol_target": vol, "started": t, "last_run": t,
            "last_decision_day": None, "peak": start, "day": t[:10], "day_start_equity": start, "halted": False,
            "legs": {s: {"cash": share, "contracts": 0, "avg": 0.0} for s in syms}}


def load_state():
    if os.path.exists(STATE):
        st = json.load(open(STATE))
        if st.get("strategy") == "C5":
            return st
        os.replace(STATE, STATE + ".retired")
    return new_state()


def leg_equity(leg, px, cs):
    return leg["cash"] + leg["contracts"] * cs * (px - leg["avg"])


def append_csv(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def paper_cycle(t=None, data=None):
    st = load_state()
    t = t or now()
    daily, hourly = data or market_data(t)
    daily = {s: daily[s] for s in list(markets()) + ["BTC"] if s in daily}
    hourly = {s: hourly[s] for s in markets()}
    hours = max((t - datetime.fromisoformat(st["last_run"])).total_seconds() / 3600, 0)
    side_cost = C.FEE_PER_SIDE + C.SLIPPAGE_PER_SIDE
    px = {s: float(hourly[s].iloc[-1]) for s in markets()}
    cs = {s: mk["contract_size"] for s, mk in markets().items()}

    for s, leg in st["legs"].items():  # funding since last run (conservatively always paid)
        leg["cash"] -= abs(leg["contracts"]) * cs[s] * px[s] * C.FUNDING_APR / 8760 * hours
    eq = {s: leg_equity(leg, px[s], cs[s]) for s, leg in st["legs"].items()}
    total = sum(eq.values())

    today = t.strftime("%Y-%m-%d")
    if today != st["day"]:
        st["day"], st["day_start_equity"] = today, total
    st["peak"] = max(st["peak"], total)
    if total <= st["peak"] * (1 - C.TOTAL_DRAWDOWN_HALT):
        st["halted"] = True
    flatten = st["halted"] or total <= st["day_start_equity"] * (1 - C.DAILY_LOSS_HALT)

    decided = False
    if st["last_decision_day"] != today or flatten:
        p = plan(daily, hourly, eq, {s: l["contracts"] for s, l in st["legs"].items()})
        for s, leg in st["legs"].items():
            tgt = 0 if flatten else p[s]["target"]
            if not c5.should_trade(leg["contracts"], tgt):
                continue
            realized = leg["contracts"] * cs[s] * (px[s] - leg["avg"])
            cost = abs(tgt - leg["contracts"]) * cs[s] * px[s] * side_cost
            leg["cash"] += realized - cost
            append_csv(TRADES, {"time": t.isoformat(), "market": s, "from": leg["contracts"], "to": tgt,
                                "price": px[s], "signal": p[s]["signal"], "realized": round(realized, 2),
                                "cost": round(cost, 2)})
            leg["contracts"], leg["avg"] = tgt, px[s]
        st["last_decision_day"] = today
        st["last_plan"] = p
        decided = True

    eq = {s: leg_equity(leg, px[s], cs[s]) for s, leg in st["legs"].items()}
    total = sum(eq.values())
    st["last_run"] = t.isoformat()
    append_csv(LOG, {"time": t.isoformat(), "equity": round(total, 2), "halted": st["halted"],
                     "decided": decided, **{f"{s}_contracts": st["legs"][s]["contracts"] for s in markets()},
                     **{f"{s}_price": round(px[s], 6) for s in markets()}})
    json.dump(st, open(STATE, "w"), indent=2)
    print(f"Paper equity ${total:.2f}" + (" (rebalanced)" if decided else ""))
    return total


def paper_verdict():
    if not os.path.exists(LOG):
        return False, "no paper history"
    log = pd.read_csv(LOG, parse_dates=["time"])
    days = (log.time.iloc[-1] - log.time.iloc[0]).days
    dd = float((1 - log.equity / log.equity.cummax()).max())
    ok = days >= 30 and dd <= C.GATE["max_drawdown"]
    return ok, f"{days} days, equity ${log.equity.iloc[-1]:.2f}, max DD {dd:.1%}"


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "paper"), exist_ok=True)
    if os.environ.get("LIVE_TRADING") == "yes":
        ok, why = paper_verdict()
        if not approved() or not ok:
            sys.exit(f"Refusing to trade live: approval/paper not satisfied ({why})")
        from bot.live import run_live
        use_profile(os.environ.get("LIVE_PROFILE", "normal"))
        run_live()
    else:
        t = now()
        cached = market_data(t, list(c5.ALL_MARKETS))
        for name in c5.PROFILES:
            use_profile(name)
            print(name, end=": ")
            paper_cycle(t, cached)
