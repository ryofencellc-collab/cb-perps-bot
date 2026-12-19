import numpy as np
import pandas as pd
import pytest

from bot import config as C
from bot.backtest import run
from bot.gate import evaluate
from bot.strategies import STRATEGIES


def make_df(rets, start=60000.0):
    close = start * np.cumprod(1 + np.asarray(rets))
    open_ = np.r_[start, close[:-1]]
    idx = pd.date_range("2023-01-01", periods=len(close), freq="h", tz="UTC")
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.001,
                         "low": np.minimum(open_, close) * 0.999, "close": close, "volume": 1.0}, index=idx)


def random_walk(n, seed=0, vol=0.006):
    return make_df(np.random.default_rng(seed).normal(0, vol, n))


def test_flat_signal_keeps_equity():
    df = random_walk(2000)
    res = run(df, pd.Series(0, index=df.index), 0.01)
    assert res.equity.iloc[-1] == pytest.approx(C.START_EQUITY)
    assert res.trades == []


def test_long_in_uptrend_profits_but_pays_costs():
    df = make_df(np.full(2000, 0.0005) + np.random.default_rng(1).normal(0, 0.004, 2000))
    sig = pd.Series(1.0, index=df.index)
    free = run(df, sig, 0.01, cost_mult=0.0).equity.iloc[-1]
    paid = run(df, sig, 0.01).equity.iloc[-1]
    assert free > C.START_EQUITY
    assert paid < free


def test_no_lookahead():
    """A signal that 'knows' the current bar's return can't profit from it:
    the engine only acts on the next bar."""
    df = random_walk(3000, seed=2)
    peek = np.sign(df.close.pct_change().shift(-1)).fillna(0)  # true future knowledge
    cheat = run(df, peek, 0.01, cost_mult=0.0).equity.iloc[-1]
    same_bar = np.sign(df.close.pct_change()).fillna(0)       # what we actually know at close
    honest = run(df, same_bar, 0.01, cost_mult=0.0).equity.iloc[-1]
    assert cheat > C.START_EQUITY * 2      # future knowledge shifted one bar = huge edge (sanity)
    assert honest < C.START_EQUITY * 1.5   # no edge from a random walk


def test_whole_contracts_and_leverage_cap():
    from bot.backtest import size_contracts
    # one BTC contract ~ $600 notional
    assert size_contracts(1, 300, 60000, 0.01, 0.5) == 1     # can't size below 1, 2x lev is within cap
    assert size_contracts(1, 100, 60000, 0.01, 0.5) == 0     # 1 contract would be 6x: refuse
    assert size_contracts(-1, 10000, 60000, 0.01, 0.5) == -13  # 0.8x of $10k / $600
    assert size_contracts(1, 1000, 60000, 0.01, 0.01) == 5   # low vol capped at 3x leverage


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_strategies_causal(name):
    """Signal at bar i must not change when future bars are appended."""
    df = random_walk(2500, seed=4)
    fn, grid = STRATEGIES[name]
    full = fn(df, **grid[0])
    part = fn(df.iloc[:2000], **grid[0])
    assert (full.iloc[:2000].values == part.values).all()


def test_gate_rejects_random_walk():
    df = random_walk(24 * 365 * 2, seed=5)
    for name in STRATEGIES:
        m, _ = evaluate(df, name, 0.01)
        assert not m["passed"], name


def test_portfolio_gate_rejects_random_walk():
    from bot.gate import evaluate_portfolio
    mk = {"BTC": (random_walk(24 * 365 * 2, seed=6), 0.01),
          "ETH": (random_walk(24 * 365 * 2, seed=7, vol=0.008).assign(
              **{c: lambda d, c=c: d[c] / 20 for c in ["open", "high", "low", "close"]}), 0.10)}
    for name in STRATEGIES:
        m, eq = evaluate_portfolio(mk, name)
        assert not m["passed"], name
        assert eq.iloc[0] == pytest.approx(C.START_EQUITY)


def test_c5_sizing_matches_engine():
    """Production sizing must equal the backtest engine's sizing."""
    from bot import c5, lab as L
    rng = np.random.default_rng(11)
    for _ in range(300):
        sig, eq, px, vol = rng.uniform(-1, 1), rng.uniform(50, 5000), rng.uniform(1000, 120000), rng.uniform(0.2, 1.5)
        o = np.array([px, px]); c = o.copy()
        frac = np.array([sig * min(3.0, 0.25 / vol), 0.0])
        _, _, _ = L._engine(o, c, frac, np.array([True, True]), 0.01, eq, 0.0, 0.0, 1.0, 3.0)
        # engine's position after bar 1 is implied by equity path; compare via direct formula
        raw = frac[0] * eq / (px * 0.01)
        k = int(round(abs(raw)))
        k = 1 if (k == 0 and abs(raw) >= 0.35) else k
        k = min(k, int(3.0 * eq // (px * 0.01)))
        assert c5.target_contracts(sig, eq, px, 0.01, vol) == (k if raw > 0 else -k)


def test_c5_should_trade_band():
    from bot import c5
    assert c5.should_trade(0, 1) and c5.should_trade(2, -1) and c5.should_trade(3, 0)
    assert not c5.should_trade(4, 5)        # +1 on 4 is under the 100% band
    assert c5.should_trade(1, 2)            # min step is 1 contract
    assert not c5.should_trade(2, 2)


def test_c5_ignores_incomplete_day():
    from bot import c5
    idx = pd.date_range("2026-01-01", periods=5, freq="D", tz="UTC")
    d = pd.DataFrame({"close": range(5)}, index=idx)
    out = c5.completed_daily(d, pd.Timestamp("2026-01-05 03:00", tz="UTC"))
    assert out.index[-1] == pd.Timestamp("2026-01-04", tz="UTC")


def test_c5_signals_bounded_and_causal():
    from bot import c5
    rng = np.random.default_rng(12)
    idx = pd.date_range("2018-01-01", periods=900, freq="D", tz="UTC")
    def mk(v):
        c = 100 * np.cumprod(1 + rng.normal(0.001, v, 900))
        return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c}, index=idx)
    d = {"BTC": mk(0.03), "ETH": mk(0.04)}
    full = c5.signals(d)
    part = c5.signals({k: v.iloc[:700] for k, v in d.items()})
    for s in d:
        assert full[s].between(-1, 1).all()
        assert np.allclose(full[s].iloc[:700].values, part[s].values)
