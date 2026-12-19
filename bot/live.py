"""Live execution on Coinbase US perp-style futures via the Advanced Trade API.

NOT YET VERIFIED AGAINST A REAL ACCOUNT. Before the first live run:
  1. Create a Coinbase CDP API key with trade permission (no withdraw permission).
  2. Run `python -m bot.live --check` to list your perp product IDs, balance and positions.
  3. Place and close 1 contract by hand through this module and confirm the fills match.
"""
import os
import sys
import uuid

import numpy as np

from bot import config as C
from bot.data import recent
from bot.trader import target_contracts


def client():
    from coinbase.rest import RESTClient
    return RESTClient(api_key=os.environ["COINBASE_API_KEY"], api_secret=os.environ["COINBASE_API_SECRET"])


def perp_products(cl):
    prods = cl.get_products(product_type="FUTURE", contract_expiry_type="PERPETUAL").to_dict().get("products", [])
    out = {}
    for sym, mk in C.MARKETS.items():
        for p in prods:
            if p["product_id"].startswith(mk["perp_prefix"]):
                out[sym] = p["product_id"]
    return out


def account_state(cl):
    bal = cl.get_futures_balance_summary().to_dict()["balance_summary"]
    equity = float(bal["total_usd_balance"]["value"])
    pos = {p["product_id"]: int(float(p["number_of_contracts"])) * (1 if p["side"] == "LONG" else -1)
           for p in cl.list_futures_positions().to_dict().get("positions", [])}
    return equity, pos


def order(cl, product_id, delta):
    side = cl.market_order_buy if delta > 0 else cl.market_order_sell
    return side(client_order_id=str(uuid.uuid4()), product_id=product_id, base_size=str(abs(delta)))


def run_live(strats):
    cl = client()
    ids = perp_products(cl)
    equity, pos = account_state(cl)
    peak = float(os.environ.get("LIVE_PEAK_EQUITY", equity))
    halted = equity <= peak * (1 - C.TOTAL_DRAWDOWN_HALT)
    slice_eq = equity / len(strats)
    for s in strats:
        m, pid = s["market"], ids[s["market"]]
        cur = pos.get(pid, 0)
        df = recent(C.MARKETS[m]["spot_product"], 24 * 30)
        tgt = 0 if halted else target_contracts(df, s, slice_eq, C.MARKETS[m]["contract_size"])
        if np.sign(tgt) != np.sign(cur) and tgt != cur:
            print(m, pid, cur, "->", tgt, order(cl, pid, tgt - cur).to_dict())
    print(f"Live equity ${equity:.2f}{' HALTED' if halted else ''}")


if __name__ == "__main__" and "--check" in sys.argv:
    cl = client()
    print("Perp products:", perp_products(cl))
    print("Equity, positions:", account_state(cl))
