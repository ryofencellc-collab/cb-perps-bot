"""Forward paper trader for established-but-young Solana meme coins.

Every run (about every 10 minutes on GitHub Actions):
  1. discover trending Solana pools (GeckoTerminal)
  2. safety-filter them (liquidity, age, RugCheck) -> eligible set
  3. three variants may buy from the eligible set:
       momentum : up >=10% in 1h and >=20% in 6h, more buys than sells, >=$50k 1h volume
       dip      : up >=30% in 24h but down >=8% in the last hour
       random   : a random eligible coin (control group: does any signal beat chance?)
  4. every fill and every mark uses a real Jupiter route quote for the actual size, plus a
     1% latency haircut and $0.10 network fee per swap
  5. exits: +40% take profit, -20% stop, 24h time stop (checked only at run times)
  6. safety-rejected coins are tracked for 24h to see what the filters saved us from
State lives in STATE_DIR (a separate git branch in CI).
"""
import csv
import hashlib
import json
import os
import random
from datetime import datetime, timezone

from bot.meme import config as M
from bot.meme import sources as S

STATE_DIR = os.environ.get("MEME_STATE_DIR", "meme_state")
VARIANTS = ("momentum", "dip", "random")
USDC_UNIT = 1_000_000


def now():
    return datetime.now(timezone.utc)


def _p(name):
    return os.path.join(STATE_DIR, name)


def load_state():
    if os.path.exists(_p("state.json")):
        return json.load(open(_p("state.json")))
    return {"started": now().isoformat(), "runs": 0, "rug_cache": {}, "rejects": [],
            "variants": {v: {"cash": M.BANKROLL_PER_VARIANT, "open": [], "closed": 0} for v in VARIANTS}}


def append_csv(name, row):
    path = _p(name)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def age_hours(created, t):
    try:
        c = datetime.fromisoformat(created.replace("Z", "+00:00"))
        return (t - c).total_seconds() / 3600
    except Exception:
        return None


def safety(pool, st, t):
    """Return None if eligible, else the first failing reason."""
    if pool["quote_mint"] not in M.QUOTE_MINTS or pool["base_mint"] in M.QUOTE_MINTS:
        return "not a token/SOL or token/USDC pool"
    if (pool["liquidity_usd"] or 0) < M.MIN_LIQUIDITY_USD:
        return "liquidity"
    a = age_hours(pool["created"] or "", t)
    if a is None or a < M.MIN_AGE_HOURS:
        return "too new"
    if a > M.MAX_AGE_DAYS * 24:
        return "too old"
    if (pool["fdv_usd"] or 0) > 1.5e9:
        return "large cap"
    mint = pool["base_mint"]
    rc = st["rug_cache"].get(mint)
    if rc is None or (t - datetime.fromisoformat(rc["checked"])).total_seconds() > 6 * 3600:
        res = S.rugcheck(mint)
        rc = {"checked": t.isoformat(), **(res or {"score": None, "rugged": None, "risks": []})}
        st["rug_cache"][mint] = rc
    if rc["score"] is None:
        return "rugcheck unavailable"
    if rc["rugged"]:
        return "rugged"
    if rc["score"] > M.MAX_RUGCHECK_SCORE:
        return f"rugcheck score {rc['score']}"
    bad = [r["name"] for r in rc["risks"] if r["level"] in M.REJECT_RISK_LEVELS]
    if bad:
        return "danger: " + "; ".join(bad)[:80]
    return None


def signal(variant, pool, rng):
    g = lambda k: pool.get(k) or 0.0  # noqa: E731
    if variant == "momentum":
        return g("chg_h1") >= 10 and g("chg_h6") >= 20 and (pool["buys_h1"] or 0) > (pool["sells_h1"] or 0) \
            and g("vol_h1") >= 50_000
    if variant == "dip":
        return g("chg_h24") >= 30 and g("chg_h1") <= -8
    if variant == "random":
        return rng.random() < 0.08
    return False


def liquidation_value(pos):
    q = S.jup_quote(pos["mint"], M.USDC, pos["tokens_raw"])
    if not q:
        return None
    return q["out"] / USDC_UNIT * (1 - M.LATENCY_HAIRCUT) - M.NETWORK_FEE_USD


def close(st, v, pos, value, reason, t):
    var = st["variants"][v]
    var["cash"] += max(value, 0.0)
    var["open"].remove(pos)
    var["closed"] += 1
    pnl = value - pos["cost"]
    append_csv("trades.csv", {"variant": v, "symbol": pos["symbol"], "mint": pos["mint"], "pool": pos["pool"],
                              "entry_time": pos["entry_time"], "exit_time": t.isoformat(), "reason": reason,
                              "cost": round(pos["cost"], 4), "exit_value": round(value, 4), "pnl": round(pnl, 4),
                              "ret": round(pnl / pos["cost"], 4), "entry_impact": pos.get("impact"),
                              "entry_chg_h1": pos.get("chg_h1"), "entry_chg_h24": pos.get("chg_h24")})


def run(t=None):
    t = t or now()
    os.makedirs(STATE_DIR, exist_ok=True)
    st = load_state()
    st["runs"] += 1
    rng = random.Random(int(hashlib.sha256(t.isoformat()[:16].encode()).hexdigest(), 16))

    # 1) manage open positions
    for v in VARIANTS:
        for pos in list(st["variants"][v]["open"]):
            val = liquidation_value(pos)
            if val is None:
                pos["no_route"] = pos.get("no_route", 0) + 1
                if pos["no_route"] >= 3:
                    close(st, v, pos, 0.0, "no route (dead/rugged)", t)
                continue
            pos["no_route"] = 0
            pos["value"] = val
            ret = val / pos["cost"] - 1
            held = (t - datetime.fromisoformat(pos["entry_time"])).total_seconds() / 3600
            if ret >= M.TAKE_PROFIT:
                close(st, v, pos, val, "take profit", t)
            elif ret <= M.STOP_LOSS:
                close(st, v, pos, val, "stop loss", t)
            elif held >= M.MAX_HOLD_HOURS:
                close(st, v, pos, val, "time stop", t)

    # 2) discover + filter
    pools = S.gt_pools("trending_pools", pages=(1, 2, 3))
    seen, eligible = set(), []
    tracked = {r["pool"] for r in st["rejects"]}
    for p in pools:
        if not p["pool"] or p["base_mint"] in seen:
            continue
        seen.add(p["base_mint"])
        why = safety(p, st, t)
        append_csv("candidates.csv", {"time": t.isoformat(), "pool": p["pool"], "name": p["name"],
                                      "liq": p["liquidity_usd"], "fdv": p["fdv_usd"], "chg_h1": p["chg_h1"],
                                      "chg_h24": p["chg_h24"], "eligible": why is None, "reason": why or ""})
        if why is None:
            eligible.append(p)
        elif why not in ("not a token/SOL or token/USDC pool", "too old", "large cap") and p["pool"] not in tracked \
                and p["price_usd"] and len(st["rejects"]) < M.MAX_TRACKED_REJECTS:
            st["rejects"].append({"pool": p["pool"], "name": p["name"], "reason": why, "time": t.isoformat(),
                                  "px0": p["price_usd"], "min": p["price_usd"], "max": p["price_usd"],
                                  "last": p["price_usd"]})

    # 3) entries
    held_mints = {pos["mint"] for v in VARIANTS for pos in st["variants"][v]["open"]}
    for v in VARIANTS:
        var = st["variants"][v]
        picks = [p for p in eligible if p["base_mint"] not in held_mints and signal(v, p, rng)]
        rng.shuffle(picks)
        for p in picks:
            if len(var["open"]) >= M.MAX_OPEN or var["cash"] < M.TRADE_USD + M.NETWORK_FEE_USD:
                break
            q = S.jup_quote(M.USDC, p["base_mint"], int(M.TRADE_USD * USDC_UNIT))
            if not q or q["out"] <= 0:
                continue
            cost = M.TRADE_USD + M.NETWORK_FEE_USD
            var["cash"] -= cost
            var["open"].append({"mint": p["base_mint"], "symbol": p["name"], "pool": p["pool"],
                                "entry_time": t.isoformat(), "cost": cost,
                                "tokens_raw": int(q["out"] * (1 - M.LATENCY_HAIRCUT)), "impact": q["impact"],
                                "chg_h1": p["chg_h1"], "chg_h24": p["chg_h24"], "quote_source": q["source"]})
            held_mints.add(p["base_mint"])

    # 4) counterfactual tracking of safety rejects
    keep = []
    live = S.gt_pools_multi([r["pool"] for r in st["rejects"]]) if st["rejects"] else {}
    for r in st["rejects"]:
        row = live.get(r["pool"])
        if row and row["price_usd"]:
            r["last"] = row["price_usd"]
            r["min"], r["max"] = min(r["min"], r["last"]), max(r["max"], r["last"])
        if (t - datetime.fromisoformat(r["time"])).total_seconds() / 3600 >= M.TRACK_REJECTS_HOURS:
            append_csv("rejects.csv", {"name": r["name"], "pool": r["pool"], "reason": r["reason"], "time": r["time"],
                                       "ret_24h": round(r["last"] / r["px0"] - 1, 4),
                                       "worst": round(r["min"] / r["px0"] - 1, 4),
                                       "best": round(r["max"] / r["px0"] - 1, 4)})
        else:
            keep.append(r)
    st["rejects"] = keep

    # 5) equity snapshot
    row = {"time": t.isoformat(), "candidates": len(seen), "eligible": len(eligible)}
    for v in VARIANTS:
        var = st["variants"][v]
        row[f"{v}_equity"] = round(var["cash"] + sum(p.get("value", p["cost"]) for p in var["open"]), 2)
        row[f"{v}_open"] = len(var["open"])
    append_csv("equity.csv", row)
    st["last_run"] = t.isoformat()
    json.dump(st, open(_p("state.json"), "w"), indent=1)
    print(json.dumps(row))
    return row


if __name__ == "__main__":
    run()
