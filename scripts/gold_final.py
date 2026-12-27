import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from gold_gld import *
ief=pd.read_csv(f"{ROOT}/data/IEF_1d.csv.gz",parse_dates=["date"]).set_index("date").adj_close.reindex(g.index).ffill()
B=sum(np.sign(c-c.shift(k)) for k in (21,63,252))/3; bond=np.sign(ief-ief.shift(252)).fillna(0)
BT=B*np.where(np.sign(B)==bond,1,.5)
days=pd.Series(g.index,index=g.index).shift(-1).sub(pd.Series(g.index,index=g.index)).dt.days.fillna(1)
def pr(S,cost=2,side=0,L=lev):
    pos=(S*L); pos=pos.clip(lower=0) if side>0 else pos.clip(upper=0) if side<0 else pos
    pos=pos.fillna(0); f=(pos.clip(upper=0).abs()*.01+(pos-1).clip(lower=0)*(ff+.015))*days/365
    return (pos*r.shift(-1)-pos.diff().abs().fillna(0)*cost/2e4-f).shift(1).dropna().iloc[262:]
T=np.sign(c-c.shift(60))
if __name__=="__main__":
    bh=pr(pd.Series(1.,index=c.index)); st(bh,"buy & hold sized")
    for nm,S in (("60d trend",T),("B blend 1/3/12m",B),("BT blend + bonds",BT)):
        y=st(pr(S),nm); st(pr(S,side=1),"   longs"); st(pr(S,side=-1),"   shorts"); print("   by year",(y*100).round(0).astype(int).to_dict())
    p=pr(B); x=pd.concat([p,r],axis=1).dropna(); x.columns=["p","r"]; b=x.p.cov(x.r)/x.r.var(); a=x.p-b*x.r
    print("B: t of mean %.2f, beta %.2f, extra beyond gold %.1f%%/yr (t %.2f)"%(p.mean()/p.std()*np.sqrt(len(p)),b,a.mean()*25200,a.mean()/a.std()*np.sqrt(len(a))))
    for mult in (1,1.5,2):
        q=pr(B,L=(lev*mult).clip(upper=2)); e=(1+q).cumprod(); y=(1+q).groupby(q.index.year).prod()-1
        w=q.values; R=[]
        for _ in range(5000):
            i=rng.integers(0,len(w)-20,13); R.append(np.prod(1+np.concatenate([w[j:j+20] for j in i])[:252])-1)
        R=np.array(R); print(f" size x{mult}: yearly {(e.iloc[-1]**(252/len(q))-1)*100:.1f}% worst drop {(e/e.cummax()-1).min()*100:.0f}% 2025 {y[2025]*100:+.0f}% 2026 {y[2026]*100:+.0f}% | $10k next yr: middle ${np.median(R)*1e4:.0f}, lose-chance {(R<0).mean()*100:.0f}%, 1-in-20 bad ${np.quantile(R,.05)*1e4:.0f}")
    # drawdown reference and today's order
    e=(1+p).cumprod(); dd=e/e.cummax()-1; print("B currently",f"{dd.iloc[-1]*100:.1f}% from peak; longest time under water {max((dd<0).astype(int).groupby((dd==0).cumsum()).sum())} trading days")
    print("signals now 21/63/252:",[int(np.sign(c.iloc[-1]-c.iloc[-1-k])) for k in (21,63,252)],"lev %.2f"%lev.iloc[-1],"target %.2f x"%(B*lev).iloc[-1],"= GLD shares on $10k: %.0f"%((B*lev).iloc[-1]*1e4/c.iloc[-1]))
