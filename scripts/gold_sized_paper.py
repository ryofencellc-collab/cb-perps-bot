"""Paper run of the sized gold rule. No real money, no broker. Runs after each US close on GitHub Actions.
paper/gold/bars.csv only ever grows; past rows are never rewritten. Orders decided at a close fill at the next open."""
import os, sys, datetime as dt
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
ROOT=os.path.join(os.path.dirname(__file__),".."); sys.path.insert(0,ROOT)
from bot.gold_sized import *
P=f"{ROOT}/paper/gold"; START="2026-12-28"; CASH=10000.
BOOKS={"Rule, up to 2x":dict(),"Rule, no borrowing":dict(cap=1.),"Long and short":dict(looks=LS_LOOKS,cap=2.,short=True),"Just hold GLD":None}
def new_bars(last):
    import yfinance as yf
    d=yf.download("GLD",start=str(last.date()),auto_adjust=False,progress=False,multi_level_index=False)
    d=d.rename(columns=str.lower)[["open","close"]]; d.index=pd.to_datetime(d.index).tz_localize(None).normalize()
    now=dt.datetime.now(ZoneInfo("America/New_York")); done=pd.Timestamp(now.date()) if now.hour*60+now.minute>=16*60+20 else pd.Timestamp(now.date())-pd.Timedelta(days=1)
    return d[(d.index>last)&(d.index<=done)].dropna()
def main(fetch=True):
    b=pd.read_csv(f"{P}/bars.csv",parse_dates=["date"]).set_index("date")
    if fetch:
        n=new_bars(b.index[-1])
        if len(n): n.round(4).rename_axis("date").to_csv(f"{P}/bars.csv",mode="a",header=False); b=pd.concat([b,n.round(4)])
        print("new bars",len(n))
    f=pd.read_csv(f"{ROOT}/data/macro/fred_DFF.csv"); f.columns=["d","r"]; rate=(pd.to_numeric(f.r,errors="coerce").set_axis(pd.to_datetime(f.d))/100).ffill().shift(2).reindex(b.index,method="ffill")
    live=b.index[-1]>=pd.Timestamp(START); rows=[]; eqs={}; fl=[]; c=b.close.iloc[-1]
    for k,a in BOOKS.items():
        w=pd.Series(1.,index=b.index) if a is None else target(b.close,**a)
        if live: e,x=replay(b,rate,w,START,CASH); eq,sh=e.equity.iloc[-1],int(e.shares.iloc[-1]); eqs[k]=e.equity; fl.append(x.assign(book=k)); dd=(e.equity/e.equity.cummax().clip(lower=CASH)-1).min()
        else: eq,sh,dd=CASH,0,0.
        rows.append((k,eq,(eq/CASH-1)*100,dd*100,sh,int(w.iloc[-1]*eq/c),w.iloc[-1]))
    n=len(b[START:]); t=[f"# Gold paper run (no real money)\n\nLast close: {b.index[-1].date()}, GLD ${c:.2f}. Trading day {n} of 60. Started with $10,000 each on {START}.\n",
      "| Book | Value | ROI | Worst drop | Shares now | Shares for next open |","|---|---|---|---|---|---|"]+[f"| {r[0]} | ${r[1]:,.0f} | {r[2]:+.1f}% | {r[3]:.0f}% | {r[4]} | {r[5]} |" for r in rows]+["\nRules: `reports/gold_sized_trend_rule.md`. Pass and stop marks: `reports/gold_paper_marks.md`. Exam: `reports/gold_thesis_results.txt`."]
    open(f"{P}/README.md","w").write("\n".join(t)+"\n"); print("\n".join(t))
    if live: pd.DataFrame(eqs).round(2).to_csv(f"{P}/equity.csv"); pd.concat(fl).round(4).to_csv(f"{P}/fills.csv",index=False)
if __name__=="__main__": main("--no-fetch" not in sys.argv)
