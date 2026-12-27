import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from gold_gld import *
def nd(cost=1.,look=60,ln=True,sd=True,flip=False,alln=False,L=lev,sig=None):
    tr=np.sign(c-c.shift(look)) if sig is None else sig
    if flip: tr=-tr
    f=(ff+.015)*0
    a=pd.Series(0.,index=c.index); 
    up_=(tr>0)|alln
    if ln: a=a+(on-cost/1e4)*L*up_ - (L-1).clip(lower=0)*up_*(ff+.015)/252
    d=pd.Series(0.,index=c.index)
    if sd and not alln: d=(-(c.shift(-1)/o.shift(-1)-1)-cost/1e4)*L*(tr<0)
    return (a+d).shift(1).dropna().iloc[250:]
if __name__=="__main__":
    k=np.sign(c-c.shift(60)); dn=c.shift(-1)/o.shift(-1)-1
    print("bps per session, no cost: night / day")
    for a,b in (("2004","2014"),("2015","2022"),("2023","2026"),("2004","2026"),("2026","2026")):
        f=lambda z:"%+.1f (t %.1f)"%((lambda q:(q.mean()*1e4,q.mean()/q.std()*np.sqrt(len(q))))(z.dropna()[a:b]))
        print(f" {a}-{b} all nights {f(on)} | uptrend night {f(on[k>0])} day {f(dn[k>0])} | downtrend night {f(on[k<0])} day {f(dn[k<0])}")
    for cost in (1,2,3):
        print("\nCost",cost)
        y=st(nd(cost),"NIGHT/DAY rule"); 
        if cost==1: print("  by year",(y*100).round(0).astype(int).to_dict())
        st(nd(cost,sd=False)," long side only"); st(nd(cost,ln=False)," short side only"); st(nd(cost,alln=True)," every night long"); st(nd(cost,flip=True)," opposite rule")
    st((lev.shift(1)*r).dropna().iloc[250:],"buy & hold sized")
    print(); [st(nd(1,look=q),f"ND {q}d") for q in (20,40,60,90,120,250)]
