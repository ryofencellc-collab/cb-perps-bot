import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from printers2026 import *
A={k:q for k,(q,W) in build().items()}; S=pd.read_pickle("/tmp/stockbooks.pkl"); D=pd.concat([pd.DataFrame(A),S.drop(columns=["SPY","ALL members equal"])],axis=1).reindex(IX)["2016":]; f=FF.reindex(D.index)/252; X=D.sub(f,axis=0); spy=WD.SPY.pct_change().reindex(D.index)-f
sh=lambda x:x.mean()/x.std()*np.sqrt(252)
def stack(names):
    x=X[names]; v=x.ewm(span=120,min_periods=60).std().shift(2); w=(1/v).div((1/v).sum(axis=1),axis=0); return (w*x).sum(axis=1)
def lever(x,t,cap=4.,fee=.015): v=x.ewm(span=60,min_periods=40).std().shift(2)*np.sqrt(252); k=(t/v).clip(upper=cap).fillna(0); return f+k*x-(k-1).clip(lower=0)*fee/252-k.diff().abs().fillna(0)*5e-4
pre=X[:"2025"].apply(sh); N=list(pre[pre>.4].index); print("picked on data to Dec 2025:",N); base=stack(N)
wf=pd.Series(0.,index=X.index); 
for y in range(2019,2027):
    s=X[:str(y-1)].apply(sh); n=[k for k in s[s>.4].index if X[k][str(y-1)].std()>0]; wf[str(y)]=stack(n)[str(y)]; print(y,"picked",[k[:3].strip() for k in n])
wf=wf["2019":]
def hedge(x): b=(x.rolling(252,min_periods=120).cov(spy)/spy.rolling(252,min_periods=120).var()).shift(2).fillna(0); return x-b*spy-abs(b)*.0025/252
rows=[]
for nm,x in (("STACK (hindsight-free for 2026)",base),("STACK re-picked yearly",wf),("HEDGED stack",hedge(base)),("HEDGED re-picked yearly",hedge(wf))):
    for t in (.15,.25,.40): rows.append(line(f"{nm} {t:.0%}",lever(x,t)["2016-07":]))
rows.append(line("SPY",(spy+f)["2016-07":])); rows.append(line("QQQ",WD.QQQ.pct_change()["2016-07":])); 
for L in (2,3): rows.append(line(f"SPY at {L}x",(f+L*spy-(L-1)*.015/252)["2016-07":]))
T=pd.DataFrame(rows); T["10k in Jan 2026"]=10000*(1+T["2026"]/100); print(T.round(2).to_string(index=False,formatters={c:"{:.0f}".format for c in ["ROI","drop","10k in Jan 2026"]+[str(y) for y in range(2018,2027)]})); T.to_csv(f"{ROOT}/reports/printers_stack.csv",index=False)
print("\nwith-SPY link of stack %.2f; own edge after market %.1f%%/yr t %.2f"%(base.corr(spy),hedge(base).mean()*25200,sh(hedge(base))*np.sqrt(len(base)/252))); print("re-picked: edge after market %.1f%%/yr t %.2f"%(hedge(wf).mean()*25200,sh(hedge(wf))*np.sqrt(len(wf)/252)))
al=pd.Series({k:(lambda h:sh(h)*np.sqrt(len(h)/252))(hedge(X[k])) for k in X}).sort_values(ascending=False); print("t of each idea's edge after the market:",al.round(1).to_dict())
rk=lambda a:a.rank(); yrs=range(2017,2027); print("does last year's best idea repeat? year-to-year rank link:",round(np.mean([X.loc[str(y-1)].apply(sh).corr(X.loc[str(y)].apply(sh),method="spearman") for y in range(2018,2027)]),2))
