"""How far does C5 scale? $1,000 per coin across Coinbase US perp markets, up to $10,000.

The C5 rules are applied UNCHANGED to coins they were never designed on (a cross-asset out-of-sample test).
Variants (decided before running):
  C5        : as pre-registered (shorts at 30%, alts trade only with BTC's trend), 25% vol
  C5-LS     : same signals, full-size shorts
  C5-40     : C5 at 40% vol target
  M1        : fast EWMAC, full long/short, alts only with BTC's trend, 25% vol (the meme-perps standout)
Coin sets are fixed by market cap, not by backtest results.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bot import lab as L  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CS = {"BTC": 0.01, "ETH": 0.10, "XRP": 500, "SOL": 5, "DOGE": 5000, "LINK": 50, "XLM": 5000, "BCH": 1,
      "AVAX": 10, "LTC": 5, "SHIB": 10_000_000, "DOT": 100}
SETS = {  # by market cap, decided up front
    "$2k  BTC ETH": ["BTC", "ETH"],
    "$4k  +XRP SOL": ["BTC", "ETH", "XRP", "SOL"],
    "$6k  +DOGE LINK": ["BTC", "ETH", "XRP", "SOL", "DOGE", "LINK"],
    "$10k +XLM BCH AVAX LTC": ["BTC", "ETH", "XRP", "SOL", "DOGE", "LINK", "XLM", "BCH", "AVAX", "LTC"],
}
HOLDOUT = pd.Timestamp("2025-12-19 20:00", tz="UTC")
PER_COIN = 1000.0

DATA, DAILY = {}, {}
for s in CS:
    f = os.path.join(ROOT, "data", f"{s}-USD_1h.csv.gz")
    if os.path.exists(f):
        DATA[s] = pd.read_csv(f, index_col=0, parse_dates=True)
        DAILY[s] = L.daily(DATA[s])
BTC, BTC_D = DATA["BTC"], DAILY["BTC"]


def c5_parts(sym, short_w):
    df, d = DATA[sym], DAILY[sym]
    alt = sym != "BTC"
    c1 = L.s_tsmom_ens(df, d)
    c3 = L.s_ewmac(df, d, speed="all")
    if alt:
        c1 = L.o_agree(c1, L.s_tsmom_ens(BTC, BTC_D))
        c3 = L.o_agree(c3, L.s_ewmac(BTC, BTC_D, speed="all"))
    c2 = L.s_ma_ens(df, d).clip(lower=0) if short_w < 1 else L.s_ma_ens(df, d)
    if short_w < 1:
        c1, c3 = L.o_long_bias(c1, short_w), L.o_long_bias(c3, short_w)
    return ((c1 + c2 + c3) / 3).clip(-1, 1)


def m1(sym):
    df, d = DATA[sym], DAILY[sym]
    s = L.s_ewmac(df, d, speed="fast")
    return s if sym == "BTC" else L.o_agree(s, L.s_ewmac(BTC, BTC_D, speed="fast"))


VARIANTS = {
    "C5": (lambda s: c5_parts(s, 0.3), 0.25),
    "C5-LS": (lambda s: c5_parts(s, 1.0), 0.25),
    "C5-40": (lambda s: c5_parts(s, 0.3), 0.40),
    "M1": (m1, 0.25),
}
_sig = {}


def sig(v, s):
    if (v, s) not in _sig:
        _sig[(v, s)] = VARIANTS[v][0](s)
    return _sig[(v, s)]


def sleeve(v, s, a, b, cost_mult=1.0):
    df = DATA[s]
    m = (df.index >= a) & (df.index < b)
    eq, segs, to = L.simulate(df[m], sig(v, s)[m], CS[s], PER_COIN, cost_mult=cost_mult,
                              target_vol=VARIANTS[v][1], band=1.0, decide=L.daily_decide(df.index[m]))
    return eq, segs, to


def portfolio(v, coins, a, b, cost_mult=1.0):
    parts = [sleeve(v, s, a, b, cost_mult) for s in coins]
    idx = parts[0][0].index
    for p in parts[1:]:
        idx = idx.union(p[0].index)
    eq = sum(p[0].reindex(idx).ffill().fillna(PER_COIN) for p in parts)
    return eq, np.concatenate([p[1] for p in parts]), sum(p[2] for p in parts)


def yearly(eq):
    y = pd.concat([eq.iloc[:1], eq.resample("YE").last()])
    return {str(i.year): round(r * 100) for i, r in y.pct_change().dropna().items()}


def main():
    pd.set_option("display.width", 250)
    # 1) per-coin, own full history before holdout (cross-asset test of C5)
    rows = []
    for s in DATA:
        start = DATA[s].index[0] + pd.Timedelta(days=220)
        for v in VARIANTS:
            eq, segs, to = sleeve(v, s, start, HOLDOUT)
            m = L.metrics(eq, segs, to)
            h, hs, ht = sleeve(v, s, HOLDOUT, DATA[s].index[-1] + pd.Timedelta(hours=1))
            hb = DATA[s].close
            rows.append({"coin": s, "variant": v, "from": start.date(), "cagr": m["cagr"], "sharpe": m["sharpe"],
                         "max_dd": m["max_drawdown"], "trades": m["trades"],
                         "holdout": h.iloc[-1] / h.iloc[0] - 1, "coin_holdout": hb.iloc[-1] / hb[hb.index >= HOLDOUT].iloc[0] - 1})
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(ROOT, "reports", "universe_per_coin.csv"), index=False)
    print("Per coin, research-period Sharpe (C5 rules unchanged):")
    print(per.pivot_table(index="coin", columns="variant", values="sharpe").round(2).to_string())
    print("\nPer coin, holdout return:")
    print(per.pivot_table(index="coin", columns="variant", values="holdout").round(3).to_string())

    # 2) portfolios at increasing capital, common window
    out = []
    for name, coins in SETS.items():
        coins = [c for c in coins if c in DATA]
        a = max(DATA[c].index[0] for c in coins) + pd.Timedelta(days=220)
        for v in VARIANTS:
            eq, segs, to = portfolio(v, coins, a, HOLDOUT)
            m = L.metrics(eq, segs, to)
            st, _, _ = portfolio(v, coins, a, HOLDOUT, cost_mult=3.0)
            h, hs, ht = portfolio(v, coins, HOLDOUT, min(DATA[c].index[-1] for c in coins) + pd.Timedelta(hours=1))
            hm = L.metrics(h, hs, ht)
            cap = PER_COIN * len(coins)
            dd_usd = float((eq.cummax() - eq).max() * cap / eq.iloc[0]) if False else float(m["max_drawdown"] * cap)
            out.append({"set": name, "variant": v, "from": a.date(), "capital": cap, "cagr": m["cagr"],
                        "sharpe": m["sharpe"], "max_dd": m["max_drawdown"], "worst_drop_$": round(dd_usd),
                        "sharpe_3x_cost": L.metrics(st, segs, 0)["sharpe"], "holdout": hm["return"],
                        "holdout_dd": hm["max_drawdown"], "yearly": yearly(eq)})
    port = pd.DataFrame(out)
    port.to_csv(os.path.join(ROOT, "reports", "universe_portfolios.csv"), index=False)
    print("\nPortfolios ($1,000 per coin):")
    print(port.drop(columns=["yearly"]).round(3).to_string(index=False))
    for r in port[port.variant.isin(["C5", "C5-LS"])].itertuples():
        print(r.set, r.variant, r.yearly)


if __name__ == "__main__":
    main()
