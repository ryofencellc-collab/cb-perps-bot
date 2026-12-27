# Gold trades that do not need a direction call (written Dec 26 before the data arrived)
Costs: ETFs 2 bp per round trip (GDX 3 bp). Real minute prices, never the official "open" print.
A. Miners night/day: buy GDX 15:59, sell 09:31; short GDX 09:31 -> 15:59. Both sides daily. Also with the forum filter (gold up 09:30-15:40).
   Reason: overnight holders are paid for gap risk; day sellers hedge. Split into 2015-2022 and 2023-2026.
B. Miners vs gold: GDX minus beta x GLD (60-day beta), 5-day z-score above 2 -> fade, exit at 0 or 10 days. Reason: ETF flow pressure reverts.
C. Selling expensive gold options: 30-day GLD iron condor, shorts at 1 implied s.d., wings at 2, opened every 21 trading days,
   priced from GVZ (Black-Scholes, same vol for all strikes), minus 4 x $0.03 per share slippage/fees, held to expiry.
   Variant: only when GVZ is above the last 21 days' realized volatility. Reason: hedgers overpay for insurance.
D. Leveraged fund decay: short equal dollars of NUGT+DUST (and JNUG+JDST), rebalanced weekly, borrow cost 5% a year each (stress 10%).
E. Crowded positions: money-manager net position / open interest, 3-year percentile; short above 90, long below 10, else flat.
   Uses Tuesday data only from the following Monday open. Reason: crowded trades unwind.
Pass: positive after costs in 2015-2022 and 2023-2026 (and before 2015 where data exist), t above 2.5 because five ideas are tested,
worst loss survivable on $10k.
