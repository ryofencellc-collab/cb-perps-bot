import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from gold_puts import *
G=g.values; V0=gv.ffill(limit=5).values; F=ff.values; n=len(G); TR=np.sign(g-g.shift(60)).values
def opt(H=63,spread=False,mode="trend",add=.005,fee=.06,k0=0.,look=60,skip=0):
    """daily P&L per $1 of premium outstanding (book = H tranches, each 1/H of premium), split into call and put parts"""
    tr=np.sign(g-g.shift(look)).values if look!=60 else TR; C=np.zeros(n); P=np.zeros(n)
    for i in range(max(look,60),n-1):
        S,v=G[i],V0[i]+add
        if v!=v or tr[i]!=tr[i] or tr[i]==0: continue
        up={"trend":tr[i]>0,"flip":tr[i]<0,"call":True,"put":False}[mode]; sg=1 if up else -1
        w=v*sqrt(H/252)*S; k1=S+sg*k0*w; k2=k1+sg*w
        def val(j):
            tau=(H-(j-i))/252
            if tau<=0: x=max(0,sg*(G[j]-k1)); return x-(max(0,sg*(G[j]-k2)) if spread else 0)
            vv=(V0[j] if V0[j]==V0[j] else v)
            x=bs(G[j],k1,tau,vv,up,F[j]); return x-(bs(G[j],k2,tau,vv,up,F[j]) if spread else 0)
        legs=2 if spread else 1; f=fee*legs
        pay=bs(S,k1,H/252,v,up,F[i])-(bs(S,k2,H/252,v-2*add,up,F[i]) if spread else 0)+f
        prev=pay; A=C if up else P
        for j in range(i+1,min(i+H,n-1)+1):
            x=val(j); A[j]+=(x-prev)/pay/H; prev=x
    s=lambda a:pd.Series(a,index=g.index)["2008-09":]
    return s(C),s(P)
def line(nm,p,show_y=False):
    sh=lambda z:z.mean()/z.std()*sqrt(252); y=p.groupby(p.index.year).sum()
    print(f"{nm:34s} ROI on premium/yr {p.mean()*25200:+.0f}% t {p.mean()/p.std()*sqrt(len(p)):.1f} Sharpe {sh(p):.2f} [08-14 {sh(p[:'2014']):.2f} | 15-22 {sh(p['2015':'2022']):.2f} | 23-26 {sh(p['2023':]):.2f}] up {(y>0).sum()}/{len(y)}")
    if show_y: print("    by year:",(y*100).round(0).astype(int).to_dict())
def acct(p,frac):
    r_=p*frac; e=(1+r_).cumprod(); y=(1+r_).groupby(r_.index.year).prod()-1
    return f"{frac:.0%} in premium: ROI {(e.iloc[-1]**(252/len(e))-1)*100:.1f}%/yr, worst drop {(e/e.cummax()-1).min()*100:.0f}%, 2025 {y[2025]*100:+.0f}%, 2026 {y[2026]*100:+.0f}%, worst year {y.min()*100:.0f}%"
if __name__=="__main__":
    for nm,k in (("F1 ATM 21d",dict(H=21)),("F2 ATM 63d PRIMARY",dict(H=63)),("F3 spread 21d",dict(H=21,spread=True)),("F4 spread 63d",dict(H=63,spread=True))):
        c_,p_=opt(**k); line(nm,c_+p_,True); line("   calls",c_); line("   puts",p_)
        for m in ("flip","call","put"): a,b=opt(mode=m,**k); line("   control: "+{"flip":"against trend","call":"always calls","put":"always puts"}[m],a+b)
        print("   account:",acct(c_+p_,.10))
    d=pd.read_csv("gx/gld_chain.csv"); S=d.spot.iloc[0]; q=d[d.dte==32]; print("\nreal ATM quotes 32 days:"); print(q[(q.strike-S).abs()<1.6][["kind","strike","bid","ask","impliedVolatility"]].to_string(),"GVZ",round(gv.iloc[-1],3))
