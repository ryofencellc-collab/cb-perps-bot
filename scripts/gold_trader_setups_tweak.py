import pandas as pd, numpy as np
T=pd.read_csv("reports/gold_trader_setups_trades.csv.gz",parse_dates=["time"])
keep=["ARB stop=opposite 2R","ARB stop=opposite 1R","NYORB 60m 2R","NYORB 30m 2R","SILVER BULLET 2R"]
rows=[]
for s in keep:
    g=T[T.setup==s].sort_values("time").reset_index(drop=True)
    # range size vs its own past 100 trades (no look-ahead)
    g["rk"]=g.risk.rolling(100,min_periods=50).apply(lambda x:(x[:-1]<x[-1]).mean(),raw=True)
    g["dow"]=g.time.dt.dayofweek
    tests={"all":g.rk.notna(),"narrow third":g.rk<1/3,"middle third":(g.rk>=1/3)&(g.rk<2/3),"wide third":g.rk>=2/3,
           "longs only":g.dir==1,"shorts only":g.dir==-1}
    for d,nm in enumerate(["Mon","Tue","Wed","Thu","Fri"]): tests[nm]=g.dow==d
    for k,m in tests.items():
        x=g[m]; tr=x.time<"2023"
        rows.append([s,k,len(x),round(x.R[tr].mean(),3),round(x.R[~tr].mean(),3)])
D=pd.DataFrame(rows,columns=["setup","filter","n","train","holdout"])
print(D.to_string(index=False))
print("\nfilters positive in BOTH periods with train>=0.05:")
print(D[(D.train>=0.05)&(D.holdout>0)&(D.n>=150)].to_string(index=False))
print("\nout of",len(D),"tests")
