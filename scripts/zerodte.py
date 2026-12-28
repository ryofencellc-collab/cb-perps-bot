import sys, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from noise_area import grid
import numpy as np, pandas as pd, numba as nb
d,op,F,NX,vw=grid("usa500idxusd"); lr=np.diff(np.log(F),axis=1,prepend=np.log(op)[:,None]); a=(d>="2024-01-01")&(d<="2024-06-30"); mv=np.diff(F[a],axis=1)[:,5:385]
print("S&P level Jan-Jun 2024 %.0f, normal one-minute move %.2f points; 0.48 = %.0f%% of it, %.2f bp; R2 if that is all %.1f%%"%(F[a].mean(),mv.std(),48/mv.std(),.48/F[a].mean()*1e4,(.48/mv.std())**2*100))
@nb.njit
def run(lr,F,NX,th,h):
    D=[];G=[];C=[]
    for i in range(len(F)):
        free=0
        for t in range(65,384):
            if t<free: continue
            s=lr[i,t-60:t].std()
            if s>0 and abs(lr[i,t])>=th*s:
                e=min(t+h,387); G.append(np.sign(lr[i,t])*(NX[i,e]/NX[i,t]-1)); C.append(.45/NX[i,t]); D.append(i); free=e+1
    return np.array(D),np.array(G),np.array(C)
E=(("2017-Apr22","2017","2022-04-30"),("May22-24","2022-05-01","2024"),("2025","2025","2025"),("2026","2026","2026"),("2025-26","2025","2026")); tt=lambda x:x.mean()/x.std()*len(x)**.5; o=[]
for th in (2,3,4):
    for h in (1,5,30,120):
        i,g,c=run(lr,F,NX,th,h); x=pd.DataFrame(dict(g=g,n=g-c),index=d[i]); r=dict(burst=th,minutes=h)
        for l,p,q in E: z=x[p:q]; r[l+" gross bp"]=z.g.mean()*1e4; r[l+" net t"]=tt(z.n)
        r["n 25-26"]=len(x["2025":]); r["net bp 25-26"]=x["2025":].n.mean()*1e4; o.append(r)
T=pd.DataFrame(o); pd.set_option("display.width",250); print(T.round(2).to_string(index=False)); b=T.loc[T["May22-24 net t"].idxmax()]; print("picked",b.round(2).to_dict()); print("last day",d[-1].date())
