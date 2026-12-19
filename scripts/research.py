"""Download data, walk-forward test every strategy on every market, write reports/research.md
and reports/gate.json. Run: python -m scripts.research [--refresh]"""
import json
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bot import config as C  # noqa: E402
from bot.data import load  # noqa: E402
from bot.gate import evaluate, evaluate_portfolio  # noqa: E402
from bot.strategies import STRATEGIES  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pct(x):
    return f"{x * 100:.1f}%"


def main(refresh=False, loader=load):
    rows, gate = [], {"generated": datetime.now(timezone.utc).isoformat(), "passed": []}
    data = {sym: (loader(mk["spot_product"], C.HISTORY_DAYS, refresh=refresh), mk["contract_size"])
            for sym, mk in C.MARKETS.items()}
    port_rows = []
    for name in STRATEGIES:
        m, _ = evaluate_portfolio(data, name)
        port_rows.append((name, m))
        gate.setdefault("candidates", {})[name] = {"params": m["params"], "passed": m["passed"],
                                                   "sharpe": m["sharpe"], "max_drawdown": m["max_drawdown"]}
        if m["passed"]:
            for sym, prm in m["params"].items():
                gate["passed"].append({"market": sym, "strategy": name, "params": prm, "portfolio": True,
                                       "metrics": {k: v for k, v in m.items() if k not in ("checks", "params")}})
        print("PORTFOLIO", name, "PASS" if m["passed"] else "fail",
              {k: round(v, 3) for k, v in m.items() if isinstance(v, float)})
    for sym, mk in C.MARKETS.items():
        df = data[sym][0]
        for name in STRATEGIES:
            m, _ = evaluate(df, name, mk["contract_size"])
            rows.append((sym, name, m))
            if m["passed"]:
                gate["passed"].append({"market": sym, "strategy": name, "params": m["last_params"], "metrics": {
                    k: v for k, v in m.items() if k not in ("checks", "last_params")}})
            print(sym, name, "PASS" if m["passed"] else "fail", {k: round(v, 3) for k, v in m.items()
                                                                if isinstance(v, float)})
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    with open(os.path.join(ROOT, "reports", "gate.json"), "w") as f:
        json.dump(gate, f, indent=2, default=str)
    lines = [
        "# Research report", "", f"Generated {gate['generated']}", "",
        f"Out-of-sample walk-forward, {C.HISTORY_DAYS} days of 1h data, ${C.START_EQUITY:.0f} start, "
        f"costs {pct(C.FEE_PER_SIDE + C.SLIPPAGE_PER_SIDE)}/side + {pct(C.FUNDING_APR)}/yr funding.", "",
        "| Market | Strategy | Return | Sharpe | Max DD | PF | Trades | Win | +Folds | 2x costs | Gate |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for sym, name, m in rows:
        fails = [k for k, v in m["checks"].items() if not v]
        lines.append(
            f"| {sym} | {name} | {pct(m['return'])} | {m['sharpe']:.2f} | {pct(m['max_drawdown'])} | "
            f"{m['profit_factor']:.2f} | {m['trades']} | {pct(m['win_rate'])} | {pct(m['positive_fold_share'])} | "
            f"{pct(m['double_cost_return'])} | {'PASS' if m['passed'] else 'fail: ' + ', '.join(fails)} |")
    lines += ["", "## Portfolio (what the bot actually trades: BTC + ETH, $500 each)", "",
              "| Strategy | Return | Sharpe | Max DD | PF | Trades | +Folds | 2x costs | Gate |",
              "|---|---|---|---|---|---|---|---|---|"]
    for name, m in port_rows:
        fails = [k for k, v in m["checks"].items() if not v]
        lines.append(
            f"| {name} | {pct(m['return'])} | {m['sharpe']:.2f} | {pct(m['max_drawdown'])} | {m['profit_factor']:.2f} | "
            f"{m['trades']} | {pct(m['positive_fold_share'])} | {pct(m['double_cost_return'])} | "
            f"{'PASS' if m['passed'] else 'fail: ' + ', '.join(fails)} |")
    lines += ["", f"**Strategies cleared for paper trading: {len(gate['passed'])} market legs**"]
    with open(os.path.join(ROOT, "reports", "research.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(refresh="--refresh" in sys.argv)
