"""0DTE options simulator: SPY, QQQ, IWM (the only stocks/ETFs with options expiring every day).

Each strategy gets $10,000 per ETF. Trade opens at the open, held to the close (expiry).
Pricing: Black-Scholes with implied vol from Cboe VIX1D at the open (actual 1-day S&P implied vol).
QQQ/IWM vol = VIX1D x (their 20-day realized vol / SPY's). Strikes on $1 grid.
Costs per contract per leg: $0.65 commission + $0.02/share slippage on entry, and again on any leg
that finishes in the money (closed before the bell).
Known limits: no volatility skew (OTM puts really cost more), no intraday stops, open/close fills.
Real-option-data results from third parties are reported alongside, because they're more trustworthy.
"""
import math
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMM, SLIP, T = 0.65, 0.02, 1 / 252


def N(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs(S, K, sig, call):
    if sig <= 0:
        return max(S - K, 0) if call else max(K - S, 0)
    d1 = (math.log(S / K) + 0.5 * sig * sig * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    return S * N(d1) - K * N(d2) if call else K * N(-d2) - S * N(-d1)


def load(t):
    return pd.read_csv(os.path.join(ROOT, "data", f"{t}_1d.csv.gz"), index_col=0, parse_dates=True)


def legs_value(legs, S):
    """legs: list of (qty_sign, K, call). Intrinsic at expiry per share."""
    return sum(q * (max(S - K, 0) if c else max(K - S, 0)) for q, K, c in legs)


def trade(kind, O, C, sig, prev_ret):
    """Returns (legs, entry premium per share [+ = we paid], max_loss_per_share or None for long-only)."""
    em = O * sig * math.sqrt(T)
    r = lambda x: float(round(x))  # noqa: E731
    atm = r(O)
    if kind == "short iron condor 1.0 EM":
        sp, lp, sc, lc = r(O - em), r(O - 1.6 * em), r(O + em), r(O + 1.6 * em)
        lp, lc = min(lp, sp - 1), max(lc, sc + 1)
        legs = [(-1, sp, False), (1, lp, False), (-1, sc, True), (1, lc, True)]
    elif kind == "short iron condor 0.5 EM":
        sp, lp, sc, lc = r(O - 0.5 * em), r(O - 1.2 * em), r(O + 0.5 * em), r(O + 1.2 * em)
        lp, lc = min(lp, sp - 1), max(lc, sc + 1)
        legs = [(-1, sp, False), (1, lp, False), (-1, sc, True), (1, lc, True)]
    elif kind == "short iron fly":
        w = max(r(em), 1)
        legs = [(-1, atm, False), (-1, atm, True), (1, atm - w, False), (1, atm + w, True)]
    elif kind == "short put spread 0.75 EM":
        sp = r(O - 0.75 * em)
        legs = [(-1, sp, False), (1, min(r(O - 1.4 * em), sp - 1), False)]
    elif kind == "long straddle":
        legs = [(1, atm, False), (1, atm, True)]
    elif kind == "long ATM option, follow yesterday":
        legs = [(1, atm, prev_ret > 0)]
    elif kind == "long lotto call 1 EM OTM":
        legs = [(1, r(O + em), True)]
    else:
        raise ValueError(kind)
    prem = sum(q * bs(O, K, sig, c) for q, K, c in legs)
    if all(q > 0 for q, _, _ in legs):
        return legs, prem, None
    # defined-risk spreads: max loss = worst intrinsic over a price grid + net premium
    grid = np.linspace(O * 0.85, O * 1.15, 601)
    worst = min(legs_value(legs, S) for S in grid)
    return legs, prem, -(worst - prem)


KINDS = ["short iron condor 1.0 EM", "short iron condor 0.5 EM", "short iron fly", "short put spread 0.75 EM",
         "long straddle", "long ATM option, follow yesterday", "long lotto call 1 EM OTM"]
RISK = {"short": 0.10, "long": 0.05, "lotto": 0.02}  # fraction of equity at risk per day


def run(tk, kind, vix1d, spy):
    d = load(tk)
    d = d[d.index >= vix1d.index[0]]
    rv = d.close.pct_change().rolling(20).std()
    rv_spy = spy.close.pct_change().rolling(20).std().reindex(d.index)
    eq, out = 10000.0, []
    prev = d.close.pct_change()
    for i, (dt, row) in enumerate(d.iterrows()):
        if dt not in vix1d.index or np.isnan(rv.shift(1).get(dt, np.nan)) or eq <= 0:
            out.append((dt, eq, 0.0, 0))
            continue
        sig = vix1d.at[dt, "open"] / 100
        if tk != "SPY":
            sig *= rv.shift(1)[dt] / rv_spy.shift(1)[dt]
        O, C = row.open, row.close
        legs, prem, maxloss = trade(kind, O, C, sig, prev.shift(1).get(dt, 0) or 0)
        nlegs = len(legs)
        if maxloss is None:  # long options: spend a fixed fraction of equity on premium
            frac = RISK["lotto"] if "lotto" in kind else RISK["long"]
            cost_pc = prem * 100 + nlegs * (COMM + SLIP * 100)
            n = int(frac * eq // cost_pc) if cost_pc > 0 else 0
        else:
            per = maxloss * 100 + nlegs * (COMM + SLIP * 100)
            n = int(RISK["short"] * eq // per) if per > 0 else 0
        if n <= 0:
            out.append((dt, eq, 0.0, 0))
            continue
        settle = legs_value(legs, C)
        itm_legs = sum(1 for q, K, c in legs if (C > K if c else C < K))
        pnl = n * (100 * (settle - prem) - nlegs * (COMM + SLIP * 100) - itm_legs * (COMM + SLIP * 100))
        eq += pnl
        out.append((dt, eq, pnl, n))
    return pd.DataFrame(out, columns=["date", "equity", "pnl", "contracts"]).set_index("date")


def stats(r):
    eq = r.equity
    days = len(eq)
    final = eq.iloc[-1]
    cagr = (max(final, 1) / 10000) ** (252 / days) - 1
    traded = r[r.contracts > 0]
    wins = (traded.pnl > 0).mean() if len(traded) else 0
    gw, gl = traded.pnl[traded.pnl > 0].sum(), -traded.pnl[traded.pnl < 0].sum()
    top3 = traded.pnl.sort_values(ascending=False).iloc[3:].sum() if len(traded) > 3 else np.nan
    return {"final_$": round(final), "cagr": cagr, "max_dd": float((1 - eq / eq.cummax()).max()),
            "win_rate": wins, "profit_factor": gw / gl if gl > 0 else np.nan,
            "avg_$_per_day": traded.pnl.mean() if len(traded) else 0, "pnl_minus_top3": top3}


def main():
    spy = load("SPY")
    vix1d = load("VIX1D")[["open"]].dropna()
    rows = []
    for tk in ("SPY", "QQQ", "IWM"):
        for k in KINDS:
            r = run(tk, k, vix1d, spy)
            rows.append({"etf": tk, "strategy": k, **stats(r)})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(ROOT, "reports", "odte_lab.csv"), index=False)
    pd.set_option("display.width", 250)
    print("0DTE sim", vix1d.index[0].date(), "->", spy.index[-1].date(), "| $10,000 per strategy per ETF")
    print(t.round(3).to_string(index=False))
    tot = t.groupby("strategy").final_.sum() if False else t.groupby("strategy")["final_$"].sum()
    print("\nAll three ETFs combined ($30,000 start):")
    print(tot.sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
