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


def test_probation_is_paper_only(tmp_path, monkeypatch):
    import json
    import bot.trader as T
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "gate.json").write_text(json.dumps({"passed": [], "candidates": {
        "tsmom": {"params": {"BTC": {"lookback": 168}, "ETH": {"lookback": 336}}, "passed": False,
                  "sharpe": 1.2, "max_drawdown": 0.32}}}))
    monkeypatch.setattr(T, "ROOT", str(tmp_path))
    assert T.load_gate() == []                       # live sees nothing
    paper = T.load_gate(paper=True)
    assert {s["market"] for s in paper} == {"BTC", "ETH"}
