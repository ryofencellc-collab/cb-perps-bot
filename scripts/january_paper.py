"""January closed-end fund trade, pretend money. Buy the frozen list at the Dec 28 2026 close, sell at the Jan 25 2027 close."""
import os, sys, pandas as pd
P=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","paper","january"); IN,OUT=pd.Timestamp("2026-12-28"),pd.Timestamp("2027-01-25"); C=.0015
def value(px,w,h):
    """px: dividend-adjusted closes. returns account value for the plain and the hedged version"""
    z=px[IN:OUT]; g=z/z.iloc[0]; f=g[w].mean(axis=1); end=(z.index==OUT)
    plain=f-C-C*end; hedged=plain-((g[list(h.index)]-1)*h).sum(axis=1)-h.abs().sum()*1e-4*(1+end); return pd.DataFrame(dict(plain=1e4*plain,hedged=1e4*hedged,spy=1e4*g.SPY,funds_up=(g[w]>1).sum(axis=1)))
def main():
    w=list(pd.read_csv(f"{P}/list.csv",index_col=0).index); h=pd.read_csv(f"{P}/hedge.csv",index_col=0).short_share; import yfinance as yf
    px=yf.download(w+list(h.index),start="2026-12-15",auto_adjust=True,progress=False)["Close"]; px.index=pd.to_datetime(px.index).tz_localize(None); px=px.ffill(limit=2); t=["# January fund trade: paper run (no real money)\n",f"Buy the 20 funds in `list.csv` at the {IN.date()} close, sell at the {OUT.date()} close. $10,000 pretend money, 0.15% a side.\n"]
    if px.index[-1]>=IN:
        v=value(px,w,h); v.round(2).to_csv(f"{P}/daily.csv"); l=v.iloc[-1]; t+=["| | Value |","|---|---|",f"| **Funds only** | **${l.plain:,.0f}** |",f"| **Funds with hedge** | **${l.hedged:,.0f}** |",f"| Same money in SPY | ${l.spy:,.0f} |",f"| Funds up | {int(l.funds_up)} of {len(w)} |",f"\nLast day {v.index[-1].date()}"+(" (closed)" if v.index[-1]>=OUT else "")+f". Missing prices: {int(px[w].iloc[-1].isna().sum())}."]
    else: t+=[f"Waiting for {IN.date()}. Last prices {px.index[-1].date()}, missing {int(px[w].iloc[-1].isna().sum())}."]
    t+=["\nRule: `reports/january_rule.md`."]; open(f"{P}/README.md","w").write("\n".join(t)+"\n"); print("\n".join(t))
if __name__=="__main__": main()
