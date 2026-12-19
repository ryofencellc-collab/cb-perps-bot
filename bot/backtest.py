"""Bar-by-bar backtester for Coinbase perp-style futures.

Realism built in:
- signal on bar close, fill on next bar open (no lookahead)
- whole contracts only (0.01 BTC / 0.10 ETH), so a small account can't size perfectly
- fees + slippage on every fill, funding charged on every open bar
- leverage cap and vol-targeted sizing
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bot import config as C


def size_contracts(direction, equity, price, contract_size, vol):
    """Vol-targeted size in whole contracts. If the account can hold one contract within the
    leverage cap, it trades at least one (small accounts can't size finer than 1 contract)."""
    if direction == 0 or vol is None or not np.isfinite(vol) or vol <= 0 or equity <= 0:
        return 0
    per = price * contract_size
    if per > C.MAX_LEVERAGE * equity:
        return 0
    raw = min(C.MAX_LEVERAGE, C.TARGET_ANNUAL_VOL / vol) * equity / per
    n = min(max(1, int(round(raw))), int(C.MAX_LEVERAGE * equity // per))
    return int(np.sign(direction)) * n


@dataclass
class Result:
    equity: pd.Series
    trades: list = field(default_factory=list)

    def metrics(self) -> dict:
        eq = self.equity
        rets = eq.pct_change().fillna(0)
        pnl = np.array([t["pnl"] for t in self.trades]) if self.trades else np.array([])
        gross_win, gross_loss = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
        years = max((eq.index[-1] - eq.index[0]).total_seconds() / (365.25 * 86400), 1e-9)
        dd = (eq / eq.cummax() - 1).min()
        sd = rets.std()
        return {
            "return": eq.iloc[-1] / eq.iloc[0] - 1,
            "cagr": (max(eq.iloc[-1], 1e-9) / eq.iloc[0]) ** (1 / years) - 1,
            "sharpe": float(rets.mean() / sd * np.sqrt(8760)) if sd > 0 else 0.0,
            "max_drawdown": float(-dd),
            "trades": int(len(pnl)),
            "win_rate": float((pnl > 0).mean()) if len(pnl) else 0.0,
            "profit_factor": float(gross_win / gross_loss) if gross_loss > 0 else (np.inf if gross_win > 0 else 0.0),
            "final_equity": float(eq.iloc[-1]),
        }


def run(df: pd.DataFrame, signal: pd.Series, contract_size: float, start_equity: float = C.START_EQUITY,
        cost_mult: float = 1.0) -> Result:
    o, c = df.open.values, df.close.values
    sig = signal.reindex(df.index).fillna(0).values
    vol = df.close.pct_change().rolling(24 * 14).std().values * np.sqrt(8760)
    side_cost = (C.FEE_PER_SIDE + C.SLIPPAGE_PER_SIDE) * cost_mult
    fund_per_bar = C.FUNDING_APR * cost_mult / 8760

    cash = start_equity          # realized equity (futures are cash-settled; we mark to market)
    contracts = 0
    entry_px = 0.0
    trade_pnl = 0.0
    trade_open = None
    trades, equity = [], np.empty(len(df))
    equity[0] = cash

    for i in range(1, len(df)):
        target_dir = sig[i - 1]
        cur_dir = np.sign(contracts)
        if target_dir != cur_dir:
            eq_now = cash + contracts * contract_size * (o[i] - entry_px)
            tgt = size_contracts(target_dir, eq_now, o[i], contract_size, vol[i - 1])
            delta = tgt - contracts
            if delta != 0:
                # realize PnL on existing position at the open
                realized = contracts * contract_size * (o[i] - entry_px)
                cost = abs(delta) * contract_size * o[i] * side_cost
                cash += realized - cost
                trade_pnl += realized - cost
                if contracts != 0 and (tgt == 0 or np.sign(tgt) != np.sign(contracts)):
                    trades.append({"entry": trade_open, "exit": df.index[i], "pnl": trade_pnl})
                    trade_pnl = 0.0
                    # cost of opening the new leg belongs to the new trade
                    if tgt != 0:
                        open_cost = abs(tgt) * contract_size * o[i] * side_cost
                        trades[-1]["pnl"] += open_cost
                        trade_pnl = -open_cost
                if contracts == 0 or np.sign(tgt) != np.sign(contracts):
                    trade_open = df.index[i]
                contracts, entry_px = tgt, o[i]
        # funding on open notional, then mark to close
        if contracts != 0:
            f = abs(contracts) * contract_size * c[i] * fund_per_bar
            cash -= f
            trade_pnl -= f
        equity[i] = cash + contracts * contract_size * (c[i] - entry_px)
        if equity[i] <= 0:
            equity[i:] = 0
            trades.append({"entry": trade_open, "exit": df.index[i], "pnl": trade_pnl})
            break
    else:
        if contracts != 0:
            last = contracts * contract_size * (c[-1] - entry_px) - abs(contracts) * contract_size * c[-1] * side_cost
            trades.append({"entry": trade_open, "exit": df.index[-1], "pnl": trade_pnl + last})

    return Result(pd.Series(equity, index=df.index), trades)
