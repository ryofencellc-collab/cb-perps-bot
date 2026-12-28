"""Grades for part 1: alpha over holding everything, luck line, team test"""
import pickle, numpy as np, pandas as pd, os
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); E={u:pickle.load(open(f"/tmp/exam{u}.pkl","rb")) for u in "AB" if os.path.exists(f"/tmp/exam{u}.pkl")}; B="Hold everything"
def alpha(y,m):
    X=np.c_[np.ones(len(m)),m]; b,*_=np.linalg.lstsq(X,y,rcond=None); e=y-X@b; v=(e@e)/(len(y)-2)*np.linalg.inv(X.T@X)[0,0]; return b[0]/v**.5 if v>0 else 0.,b[0]*252
sh=lambda z:z.mean()/z.std()*252**.5 if z.std()>0 else 0.
o=[]
for n in E["A"]["D"]:
    if n==B: continue
    q=dict(branch=E["A"]["b"][n],method=n)
    for u in E: D=E[u]["D"]; m=D[B]; q[u+" pick t"]=alpha(D[n]["2009":"2016"].values,m["2009":"2016"].values)[0]; q[u+" judge t"],q[u+" judge alpha%"]=[v*k for v,k in zip(alpha(D[n]["2017":].values,m["2017":].values),(1,100))]; q[u+" per risk"]=sh(D[n]["2017":]); gr=(E[u]["W"][n]*np.nan_to_num(E[u]["x"])).sum(1); gm=(E[u]["W"][B]*np.nan_to_num(E[u]["x"])).sum(1); q[u+" before cost t"]=alpha(gr[D.index>="2017"],gm[D.index>="2017"])[0]; q[u+" 2026"]=((1+D[n]["2026":]).prod()-1)*100
    o.append(q)
T=pd.DataFrame(o)
if __name__=="__main__":
    # luck line
    A=E["A"]; ix=A["D"].index; k=ix>="2017"; g=np.nan_to_num(A["x"][k]).astype("float32"); n=len(g); m=A["D"][B][k].values; Xm=np.c_[np.ones(n),m]; Pm=np.linalg.pinv(Xm); names=list(T.method); cost={a:A["D"][a][k].values-(A["W"][a][k]*g).sum(1) for a in names}; r=np.random.default_rng(0); S=r.integers(400,n-400,1000); mx=np.zeros(1000); mn=np.zeros(1000); i11=np.linalg.inv(Xm.T@Xm)[0,0]; allt=[]
    for a in names:
        w=A["W"][a][k]; c=cost[a]; K=np.empty((n,1000),"float32"); pass
        for j,s in enumerate(S): K[:,j]=np.einsum("ij,ij->i",np.concatenate([w[-s:],w[:-s]]),g)+np.concatenate([c[-s:],c[:-s]])
        b=Pm@K; e=K-Xm@b; t=b[0]/np.sqrt((e**2).sum(0)/(n-2)*i11); mx=np.fmax(mx,t); mn=np.fmin(mn,t)
    line=np.quantile(mx,.95); print(f"LUCK LINE: best of {len(names)} by pure luck reaches alpha t {np.median(mx):.1f} typically, {line:.1f} at the 95% line; worst {np.median(mn):.1f}")
    def grade(q):
        b=[q["A judge t"],q.get("B judge t",0)]
        if q["A pick t"]>1.5 and q["A judge t"]>line and b[1]>0 and q["A 2026"]>0: return "WINNER"
        if q["A pick t"]>0 and b[0]>1 and b[1]>0: return "HELPS"
        if b[0]<-1 or (q["A per risk"]<0 and q.get("B per risk",0)<0): return "HURTS"
        return "nothing"
    T["grade"]=[grade(q) for _,q in T.iterrows()]; pd.set_option("display.width",220,"display.max_rows",200); print(T.sort_values("A judge t",ascending=False).round(1).to_string(index=False)); print(T.grade.value_counts().to_dict()); print(T.groupby("branch")[["A pick t","A judge t","B judge t","A per risk","B per risk"]].mean().round(2).sort_values("A judge t",ascending=False).to_string()); print("rank link pick vs judge A: %.2f, judge A vs judge B: %.2f"%(T["A pick t"].corr(T["A judge t"],method="spearman"),T["A judge t"].corr(T["B judge t"],method="spearman"))); T.round(3).to_csv(f"{R}/reports/math_exam_grades.csv",index=False)
    print("\nTEAM TEST"); real=T[T.branch!="Fake"]; t10=real.nlargest(10,"A pick t").method.tolist(); print("ten best by pick years:",t10)
    for u in E:
        D=E[u]["D"]; m=D[B]; print(" exam",u,"hold everything per risk",round(sh(m["2017":]),2))
        for l,c in (("ten best",t10),("all methods",real.method.tolist()),("signals only, no portfolio math",real[~real.branch.isin(["Portfolio math","Online learning"])].method.tolist())):
            y=D[c].mean(axis=1); a=lambda p,q:alpha(y[p:q].values,m[p:q].values)[0]; e=(1+y["2017":]*(.10/(y["2009":"2016"].std()*252**.5))).cumprod(); print(f"   {l:32s} per risk {sh(y['2017':]):.2f} alpha t {a('2017','2026'):+.1f} | 17-19 {a('2017','2019'):+.1f} 20-22 {a('2020','2022'):+.1f} 23-26 {a('2023','2026'):+.1f} 2026 {((1+y['2026':]).prod()-1)*100:+.1f}% | at 10% swings ROI {(e.iloc[-1]**(252/len(e))-1)*100:.1f}% drop {(e/e.cummax()-1).min()*100:.0f}%")
