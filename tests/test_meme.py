"""Offline tests for the meme scanner with mocked data sources."""
from datetime import datetime, timedelta, timezone

import pytest

from bot.meme import config as M
from bot.meme import scanner as SC


def pool(i, **kw):
    t = datetime(2026, 12, 1, tzinfo=timezone.utc)
    base = {"pool": f"P{i}", "name": f"COIN{i} / SOL", "base_mint": f"MINT{i}", "quote_mint": M.SOL,
            "price_usd": 1.0, "liquidity_usd": 300_000, "fdv_usd": 5e6, "created": (t - timedelta(days=3)).isoformat(),
            "chg_m5": 0, "chg_h1": 15, "chg_h6": 30, "chg_h24": 50, "buys_h1": 200, "sells_h1": 100,
            "vol_h1": 90_000, "vol_h24": 1e6}
    base.update(kw)
    return base


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(SC, "STATE_DIR", str(tmp_path))
    prices = {}

    def quote(inp, out, amt, slippage_bps=300):
        if inp == M.USDC:   # buy: 1 token per $ at price 1 -> raw 1e6 per token unit
            return {"in": amt, "out": int(amt / prices.get(out, 1.0)), "impact": 0.01, "source": "mock"}
        p = prices.get(inp)
        if p is None:
            return None
        return {"in": amt, "out": int(amt * p), "impact": 0.01, "source": "mock"}

    monkeypatch.setattr(SC.S, "jup_quote", quote)
    monkeypatch.setattr(SC.S, "rugcheck", lambda m: {"score": 5, "rugged": False, "risks": []}
                        if m != "MINTBAD" else {"score": 80, "rugged": False, "risks": []})
    monkeypatch.setattr(SC.S, "gt_pools_multi", lambda a: {})
    return prices, monkeypatch


def test_entry_costs_and_take_profit(env):
    prices, mp = env
    t0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
    mp.setattr(SC.S, "gt_pools", lambda *a, **k: [pool(1)])
    prices["MINT1"] = 1.0
    SC.run(t0)
    st = SC.load_state()
    pos = st["variants"]["momentum"]["open"][0]
    assert pos["cost"] == pytest.approx(M.TRADE_USD + M.NETWORK_FEE_USD)
    assert st["variants"]["momentum"]["cash"] == pytest.approx(M.BANKROLL_PER_VARIANT - pos["cost"])
    # flat price: liquidation value is below cost (haircuts + fees)
    mp.setattr(SC.S, "gt_pools", lambda *a, **k: [])
    SC.run(t0 + timedelta(minutes=10))
    pos = SC.load_state()["variants"]["momentum"]["open"][0]
    assert pos["value"] < pos["cost"] * 0.99
    # price +60% -> take profit
    prices["MINT1"] = 1.6
    SC.run(t0 + timedelta(minutes=20))
    st = SC.load_state()
    assert st["variants"]["momentum"]["open"] == []
    assert st["variants"]["momentum"]["cash"] > M.BANKROLL_PER_VARIANT


def test_safety_filters(env):
    prices, mp = env
    t0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
    pools = [pool(2, liquidity_usd=10_000), pool(3, created=(t0 - timedelta(hours=2)).isoformat()),
             pool("BAD", base_mint="MINTBAD")]
    mp.setattr(SC.S, "gt_pools", lambda *a, **k: pools)
    row = SC.run(t0)
    assert row["eligible"] == 0
    st = SC.load_state()
    assert all(not st["variants"][v]["open"] for v in SC.VARIANTS)
    assert len(st["rejects"]) == 3


def test_dead_token_closes_at_zero(env):
    prices, mp = env
    t0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
    mp.setattr(SC.S, "gt_pools", lambda *a, **k: [pool(4)])
    prices["MINT4"] = 1.0
    SC.run(t0)
    del prices["MINT4"]            # no route anymore
    mp.setattr(SC.S, "gt_pools", lambda *a, **k: [])
    for k in range(1, 4):
        SC.run(t0 + timedelta(minutes=10 * k))
    st = SC.load_state()
    assert st["variants"]["momentum"]["open"] == []
    assert st["variants"]["momentum"]["cash"] == pytest.approx(M.BANKROLL_PER_VARIANT - M.TRADE_USD - M.NETWORK_FEE_USD)
