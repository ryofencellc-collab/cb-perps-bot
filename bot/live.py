"""Live execution of C5 on Coinbase US perp-style futures via the Advanced Trade API.

NOT YET VERIFIED AGAINST A REAL ACCOUNT. Before the first live run:
  1. Create a Coinbase CDP API key with trade permission only (never withdraw).
  2. `python -m bot.live --check` lists perp product IDs, balance and positions.
  3. Open and close 1 contract by hand through `order()` and confirm fills and fees.
  4. Set LIVE_PEAK_EQUITY / state storage on the host so drawdown halts survive restarts.

Same rules as paper: rebalance on the first run of each UTC day; flatten on -10% day or
-50% from peak.
"""
import json
import os
import sys
import uuid
from datetime import datetime, timezone

from bot import c5
from bot import config as C

STATE = os.environ.get("LIVE_STATE", os.path.join(os.path.dirname(os.path.dirname(__file__)), "live_state.json"))


def client():
    from coinbase.rest import RESTClient
    return RESTClient(api_key=os.environ["COINBASE_API_KEY"], api_secret=os.environ["COINBASE_API_SECRET"])


def perp_products(cl):
    prods = cl.get_products(product_type="FUTURE", contract_expiry_type="PERPETUAL").to_dict().get("products", [])
    from bot.trader import markets
    return {sym: p["product_id"] for sym, mk in markets().items() for p in prods
            if p["product_id"].startswith(mk["perp_prefix"])}


def account_state(cl):
    bal = cl.get_futures_balance_summary().to_dict()["balance_summary"]
    equity = float(bal["total_usd_balance"]["value"])
    pos = {p["product_id"]: int(float(p["number_of_contracts"])) * (1 if p["side"] == "LONG" else -1)
           for p in cl.list_futures_positions().to_dict().get("positions", [])}
    return equity, pos


def order(cl, product_id, delta):
    side = cl.market_order_buy if delta > 0 else cl.market_order_sell
    return side(client_order_id=str(uuid.uuid4()), product_id=product_id, base_size=str(abs(delta)))


def run_live():
    from bot.trader import market_data, plan  # plan() uses the active trader profile
    t = datetime.now(timezone.utc)
    today = t.strftime("%Y-%m-%d")
    st = json.load(open(STATE)) if os.path.exists(STATE) else {"peak": 0, "day": None, "day_start": 0,
                                                              "last_decision_day": None, "halted": False}
    cl = client()
    ids = perp_products(cl)
    equity, pos = account_state(cl)
    if st["day"] != today:
        st["day"], st["day_start"] = today, equity
    st["peak"] = max(st["peak"], equity)
    if equity <= st["peak"] * (1 - C.TOTAL_DRAWDOWN_HALT):
        st["halted"] = True
    flatten = st["halted"] or equity <= st["day_start"] * (1 - C.DAILY_LOSS_HALT)
    if st["last_decision_day"] != today or flatten:
        daily, hourly = market_data(t)
        from bot.trader import markets
        mk = markets()
        cur = {s: pos.get(ids[s], 0) for s in mk}
        share = {s: equity / len(mk) for s in mk}
        p = plan(daily, hourly, share, cur)
        for s in mk:
            tgt = 0 if flatten else p[s]["target"]
            if c5.should_trade(cur[s], tgt):
                print(s, ids[s], cur[s], "->", tgt, order(cl, ids[s], tgt - cur[s]).to_dict())
        st["last_decision_day"] = today
    json.dump(st, open(STATE, "w"))
    print(f"Live equity ${equity:.2f}{' HALTED' if st['halted'] else ''}")


if __name__ == "__main__" and "--check" in sys.argv:
    cl = client()
    print("Perp products:", perp_products(cl))
    print("Equity, positions:", account_state(cl))
