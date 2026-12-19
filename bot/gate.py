"""Walk-forward research + go-live gate.

For each fold: pick parameters on the past 12 months (in-sample), then trade the
NEXT 3 months with those frozen parameters (out-of-sample). Only out-of-sample
results count toward the gate. Parameters are never chosen on data they're scored on.
"""
import numpy as np
import pandas as pd

from bot import config as C
from bot.backtest import Result, run
from bot.strategies import STRATEGIES

TRAIN_BARS = 24 * 365
TEST_BARS = 24 * 91


def walk_forward(df, name, contract_size, cost_mult=1.0, chosen=None, start_equity=None):
    fn, grid = STRATEGIES[name]
    sigs = {i: fn(df, **p) for i, p in enumerate(grid)}  # causal signals, safe to precompute
    eq_parts, trades, folds, picks = [], [], [], []
    equity = C.START_EQUITY if start_equity is None else start_equity
    start = TRAIN_BARS
    k = 0
    while start + TEST_BARS // 2 <= len(df):
        tr = df.iloc[start - TRAIN_BARS:start]
        te = df.iloc[start - 1:start + TEST_BARS]
        if chosen is None:
            best, best_score = 0, -np.inf
            for i in sigs:
                m = run(tr, sigs[i], contract_size).metrics()
                score = m["sharpe"] if m["trades"] >= 10 else -np.inf
                if score > best_score:
                    best, best_score = i, score
        else:
            best = chosen[k]
        picks.append(best)
        res = run(te, sigs[best], contract_size, start_equity=equity, cost_mult=cost_mult)
        folds.append(res.equity.iloc[-1] / res.equity.iloc[0] - 1)
        eq_parts.append(res.equity.iloc[1:] if eq_parts else res.equity)
        trades += res.trades
        equity = res.equity.iloc[-1]
        start += TEST_BARS
        k += 1
        if equity <= 0:
            break
    oos = Result(pd.concat(eq_parts), trades)
    return oos, folds, picks, [grid[i] for i in picks]


def _checks(m):
    g = C.GATE
    checks = {
        "trades": m["trades"] >= g["min_trades"],
        "profit_factor": m["profit_factor"] >= g["min_profit_factor"],
        "sharpe": m["sharpe"] >= g["min_sharpe"],
        "drawdown": m["max_drawdown"] <= g["max_drawdown"],
        "consistency": m["positive_fold_share"] >= g["min_positive_fold_share"],
        "double_costs": (m["double_cost_return"] > 0) or not g["must_survive_double_costs"],
    }
    m["checks"] = checks
    m["passed"] = all(checks.values())
    return m


def evaluate(df, name, contract_size):
    oos, folds, picks, params = walk_forward(df, name, contract_size)
    stress, _, _, _ = walk_forward(df, name, contract_size, cost_mult=2.0, chosen=picks)
    m = oos.metrics()
    m["positive_fold_share"] = float(np.mean([f > 0 for f in folds])) if folds else 0.0
    m["folds"] = len(folds)
    m["double_cost_return"] = stress.metrics()["return"]
    m["last_params"] = params[-1] if params else None
    return _checks(m), oos


def evaluate_portfolio(markets, name):
    """What the live bot actually runs: one strategy on every market, equity split evenly.
    markets: {symbol: (df, contract_size)}. Same gate, applied to the combined account."""
    share = C.START_EQUITY / len(markets)
    curves, stress_curves, trades, params = [], [], [], {}
    for sym, (df, cs) in markets.items():
        oos, _, picks, prm = walk_forward(df, name, cs, start_equity=share)
        st, _, _, _ = walk_forward(df, name, cs, cost_mult=2.0, chosen=picks, start_equity=share)
        curves.append(oos.equity)
        stress_curves.append(st.equity)
        trades += oos.trades
        params[sym] = prm[-1] if prm else None
    idx = sorted(set().union(*[c.index for c in curves]))
    eq = sum(c.reindex(idx).ffill().fillna(share) for c in curves)
    st = sum(c.reindex(idx).ffill().fillna(share) for c in stress_curves)
    m = Result(eq, trades).metrics()
    chunks = [eq.iloc[i:i + TEST_BARS] for i in range(0, len(eq), TEST_BARS)]
    folds = [c.iloc[-1] / c.iloc[0] - 1 for c in chunks if len(c) > TEST_BARS // 2]
    m["positive_fold_share"] = float(np.mean([f > 0 for f in folds])) if folds else 0.0
    m["folds"] = len(folds)
    m["double_cost_return"] = float(st.iloc[-1] / st.iloc[0] - 1)
    m["params"] = params
    return _checks(m), eq
