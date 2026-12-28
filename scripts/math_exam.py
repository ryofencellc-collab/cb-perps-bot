"""Part 1 of reports/math_exam_prereg.md. S[t] uses data up to close t. Returns dict name -> (branch, matrix, kind) kind 's' signal, 'w' raw weights."""
import os, sys, time, warnings, numpy as np, pandas as pd, numba as nb, pickle
warnings.filterwarnings("ignore"); np.seterr(all="ignore")
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..")
UA="SPY QQQ IWM EFA EEM EWJ EWZ FXI XLK XLF XLE XLV XLU XLP SMH XBI VNQ TLT IEF LQD HYG EMB TIP GLD SLV GDX USO UNG DBA DBB UUP FXY".split()
def data(which):
    P=pd.read_csv(f"{R}/wd/wide.csv.gz",index_col=0,parse_dates=True); P=P[P.index.weekday<5]
    if which=="A": P=P[UA]
    else: P=P[[c for c in P if c not in UA+["SHY","BND","DBMF","KMLM","CTA","BITO"] and P[c].first_valid_index()<pd.Timestamp("2010-12-31")]]
    ff=pd.read_csv(f"{R}/data/macro/fred_DFF.csv"); ff=pd.Series(pd.to_numeric(ff.iloc[:,1],errors="coerce").values,index=pd.to_datetime(ff.iloc[:,0])).reindex(P.index,method="ffill")/100/252
    P=P.ffill(limit=5); r=P.pct_change(fill_method=None); r=r.where(r.abs()<.4,0).where(P.notna()&P.shift().notna()); return P,r,ff
sw=np.lib.stride_tricks.sliding_window_view
def rs(x,w): return pd.DataFrame(x).rolling(w,min_periods=max(min(w,5),int(w*.8))).sum().values
def rm(x,w): return pd.DataFrame(x).rolling(w,min_periods=max(min(w,5),int(w*.8))).mean().values
def rsd(x,w): return pd.DataFrame(x).rolling(w,min_periods=max(min(w,5),int(w*.8))).std().values
def lag(x,k): o=np.full_like(x,np.nan,dtype=float); o[k:]=x[:len(x)-k]; return o
def nz(x,w=250): s=np.sqrt(rm(np.square(x),w)); return np.clip(np.nan_to_num(x/s),-2,2)/2      # not de-meaned: sign is kept
def filt(L,c):  # causal linear filter, c[0] = newest
    w=len(c); o=np.full(L.shape,np.nan); o[w-1:]=np.einsum("tnw,w->tn",sw(L,w,axis=0),c[::-1]); return o
def cs(x): m=np.nanmean(x,1,keepdims=True); s=np.nanstd(x,1,keepdims=True); return np.clip(np.nan_to_num((x-m)/s),-2,2)/2
def hold(S,k): return pd.DataFrame(S).rolling(k,min_periods=1).mean().values
# ---------- numba helpers
@nb.njit
def ema(x,a):
    o=np.zeros_like(x); 
    for j in range(x.shape[1]):
        m=0.
        for t in range(x.shape[0]):
            if x[t,j]==x[t,j]: m+=a*(x[t,j]-m)
            o[t,j]=m
    return o
@nb.njit
def hmm(x,out,start,refit=250,win=1000):
    T=len(x); mu=np.array([.05,-.05]); sd=np.array([.7,1.5]); A=np.array([[.97,.03],[.05,.95]]); p=np.array([.5,.5])
    for t in range(start,T):
        if (t-start)%refit==0:
            y=x[max(0,t-win):t]; n=len(y)
            for it in range(25):
                f=np.zeros((n,2)); c=np.zeros(n); b=np.ones((n,2)); B=np.zeros((n,2))
                for k in range(2): B[:,k]=np.exp(-.5*((y-mu[k])/sd[k])**2)/sd[k]+1e-12
                f[0]=.5*B[0]; c[0]=f[0].sum(); f[0]/=c[0]
                for i in range(1,n):
                    for k in range(2): f[i,k]=(f[i-1,0]*A[0,k]+f[i-1,1]*A[1,k])*B[i,k]
                    c[i]=f[i].sum(); f[i]/=c[i]
                for i in range(n-2,-1,-1):
                    for k in range(2): b[i,k]=(A[k,0]*B[i+1,0]*b[i+1,0]+A[k,1]*B[i+1,1]*b[i+1,1])/c[i+1]
                g=f*b; X=np.zeros((2,2))
                for i in range(n-1):
                    for k in range(2):
                        for l in range(2): X[k,l]+=f[i,k]*A[k,l]*B[i+1,l]*b[i+1,l]/c[i+1]
                for k in range(2):
                    G=g[:,k].sum(); A[k]=X[k]/X[k].sum(); mu[k]=(g[:,k]*y).sum()/G; sd[k]=max(.2,((g[:,k]*(y-mu[k])**2).sum()/G)**.5)
            p=f[-1]/f[-1].sum()
        q0=p[0]*A[0,0]+p[1]*A[1,0]; q1=1-q0; b0=np.exp(-.5*((x[t]-mu[0])/sd[0])**2)/sd[0]+1e-12; b1=np.exp(-.5*((x[t]-mu[1])/sd[1])**2)/sd[1]+1e-12; z=q0*b0+q1*b1; p=np.array([q0*b0/z,q1*b1/z]); n0=p[0]*A[0,0]+p[1]*A[1,0]; out[t]=n0*mu[0]+(1-n0)*mu[1]
@nb.njit
def bocpd(x,out,H=1/250.,M=600,k0=20.):
    T=len(x); lp=np.zeros(M); lp[0]=1.; S=np.zeros(M); n=np.zeros(M)
    for t in range(T):
        m=S/(n+k0); v=1+1/(n+k0); pr=np.exp(-.5*(x[t]-m)**2/v)/np.sqrt(v)*lp; tot=pr.sum()
        if tot<=0: lp[:]=0; lp[0]=1.; S[:]=0; n[:]=0; continue
        q=np.zeros(M); q[1:]=pr[:-1]*(1-H); q[M-1]+=pr[M-1]*(1-H); q[0]=tot*H; q/=q.sum(); S[1:]=S[:-1]+x[t]; n[1:]=n[:-1]+1; S[0]=0; n[0]=0; lp=q; out[t]=(lp*(S/(n+k0))).sum()
@nb.njit
def markov(x,out,order,dec=.999):
    C=np.ones((2**order,2))*5; s=0; M=2**order
    for t in range(len(x)):
        u=1 if x[t]>0 else 0; C*=dec; C+= (1-dec)*5; C[s,u]+=1; s=(s*2+u)%M; out[t]=C[s,1]/C[s].sum()-.5
@nb.njit
def ctw(x,out,D=6):
    # context mixing: average of KT predictors for context lengths 0..D weighted by their past log-likelihood
    C=[np.ones((2**d,2))*.5 for d in range(D+1)]; L=np.zeros(D+1); s=0
    for t in range(len(x)):
        u=1 if x[t]>0 else 0
        for d in range(D+1): c=C[d][s%(2**d)]; L[d]=L[d]*.999+np.log(c[u]/(c[0]+c[1])); c[u]+=1
        s=(s*2+u)%(2**D); w=np.exp(L-L.max()); w/=w.sum(); p=0.
        for d in range(D+1): c=C[d][s%(2**d)]; p+=w[d]*c[1]/(c[0]+c[1])
        out[t]=p-.5
@nb.njit
def knn(x,out,m=5,K=25,win=2000):
    T=len(x)
    for t in range(500,T):
        a=max(m,t-win); n=t-1-a; d=np.empty(n)
        for i in range(n):
            q=0.
            for k in range(m): e=x[a+i-k]-x[t-k]; q+=e*e
            d[i]=q
        o=np.argpartition(d,K)[:K]; s=0.
        for i in o: s+=x[a+i+1]
        out[t]=s/K
@nb.njit
def permH(x,out,w=120):
    T=len(x); code=np.zeros(T,np.int64)
    for t in range(2,T):
        a,b,c=x[t-2],x[t-1],x[t]; code[t]=(a<b)*4+(b<c)*2+(a<c)
    for t in range(w+2,T):
        h=np.zeros(8)
        for i in range(t-w+1,t+1): h[code[i]]+=1
        p=h/w; e=0.
        for q in p:
            if q>0: e-=q*np.log(q)
        out[t]=e
@nb.njit
def higuchi(x,out,w=120):
    ks=np.array([1,2,4,8]); lk=np.log(1/ks); lk=lk-lk.mean()
    for t in range(w,len(x)):
        y=x[t-w+1:t+1]; l=np.empty(4)
        for i in range(4):
            k=ks[i]; s=0.; c=0
            for j in range(k,w): s+=abs(y[j]-y[j-k]); c+=1
            l[i]=np.log(s/c/k+1e-12)
        out[t]=(lk*l).sum()/(lk*lk).sum()
@nb.njit
def hawkes(x,out,b=.1):
    h=0.
    for t in range(len(x)): h=h*(1-b)+(1. if x[t]<-1.5 else 0.); out[t]=h
@nb.njit
def qlearn(st,x,out,al=.01,cost=.02):
    Q=np.zeros((st.max()+1,3,3)); pos=1
    for t in range(1,len(x)):
        s=st[t-1]
        for a in range(3):    # learn from what each action would have earned
            r=(a-1)*x[t]-cost*abs(a-pos); Q[s,pos,a]+=al*(r+.9*Q[st[t],a].max()-Q[s,pos,a])
        pos=int(np.argmax(Q[st[t],pos])); out[t]=pos-1
def each(f,X,*a):
    o=np.zeros(X.shape)
    for j in range(X.shape[1]):
        i=np.where(np.isfinite(X[:,j]))[0]
        if len(i)>1100: y=np.zeros(len(i)); f(X[i,j].copy(),y,*a); o[i,j]=y
    return o
def simplex(v):
    u=np.sort(v)[::-1]; c=np.cumsum(u)-1; k=np.where(u-c/np.arange(1,len(v)+1)>0)[0][-1]; return np.maximum(v-c[k]/(k+1),0)
def build(P,r,ff):
    x=(r.sub(ff,axis=0)).values; T,N=x.shape; L=np.log(P.values/P.bfill().values[0]); live=np.isfinite(x); vol=pd.DataFrame(x).ewm(span=60,min_periods=40).std().values; z=np.clip(x/lag(vol,1),-6,6); z0=np.nan_to_num(z); Z=np.where(live,np.cumsum(z0,0),np.nan); O={}; t0=time.time(); ix=P.index
    def add(b,n,S,k="s"): O[n]=(b,np.where(live&np.isfinite(vol),np.nan_to_num(S),0).astype("float32"),k)
    def m(w): return rs(z,w)/w**.5
    s20=np.sign(m(20)); reb=[t for t in range(500,T) if t%21==0]; wk=[t for t in range(500,T) if t%5==0]
    def every(times,f,shape=None):
        S=np.zeros((T,N)); 
        for i,t in enumerate(times):
            a=np.where(np.isfinite(x[t-250:t+1]).all(0))[0]
            if len(a)<8: continue
            v=np.zeros(N); v[a]=np.nan_to_num(f(t,a)); e=times[i+1] if i+1<len(times) else T; S[t:e]=v
        return S
    b="Statistics"
    for w in (20,60,250): add(b,f"Average return, {w} days",np.clip(m(w),-2,2)/2)
    def slope(w): c=np.arange(w)[::-1]-(w-1)/2.; return filt(np.nan_to_num(Z),c/(c**2).sum())
    add(b,"Regression line, 60 days",nz(slope(60))); add(b,"Regression line, 120 days",nz(slope(120)))
    add(b,"Exponential averages 16/64",nz(ema(z,1/16.)-ema(z,1/64.))); add(b,"Holt double smoothing",nz(ema(ema(z,.05),.05)*2-ema(z,.05)))
    ac=lambda k,w:rm(z*lag(z,k),w)/rm(z*z,w); add(b,"Autoregression, 1 day",nz(ac(1,250)*z0)); add(b,"Autoregression, 5 days",nz(sum(ac(k,250)*lag(z0,k-1) for k in range(1,6))))
    vr=lambda q,w:rm(rs(z,q)**2,w)/q/rm(z*z,w); add(b,"Variance ratio test",nz((vr(5,250)-1)*rs(z,5))); q_=np.array([1,2,4,8,16,32]); lq=np.log(q_)-np.log(q_).mean(); H=sum(l*np.log(np.sqrt(rm(rs(z,int(q))**2,250))) for l,q in zip(lq,q_))/(lq**2).sum(); add(b,"Hurst exponent",nz((H-.5)*s20))
    run=rs((np.sign(z)!=np.sign(lag(z,1))).astype(float),120); add(b,"Runs test",nz((60-run)*s20)); add(b,"Reversal, 5 days",-np.clip(m(5),-2,2)/2); zz=(Z-rm(Z,20))/rsd(Z,20); add(b,"Bollinger z-score reversal",-np.clip(zz,-2,2)/2)
    dZ=np.nan_to_num(Z-lag(Z,1)); d0=lag(Z,1)-rm(lag(Z,1),60); kap=-rm(d0*dZ,250)/rm(d0**2,250); add(b,"Ornstein-Uhlenbeck pull",nz(np.where(kap>0,-kap*(Z-rm(Z,60)),0)))
    sk=rm(z**3,120)/rm(z**2,120)**1.5; add(b,"Skewness (sell lottery)",cs(-sk)); add(b,"Kurtosis (fat tails)",cs(-rm(z**4,120)/rm(z**2,120)**2)); med=pd.DataFrame(z).rolling(120,min_periods=100).median().values; add(b,"Median return, 120 days",nz(med)); up=rm((z>0).astype(float),120)-.5; add(b,"Share of up days",nz(up))
    b="Signal processing"; Zc=np.nan_to_num(Z); win=256; h=np.hanning(win); D=np.zeros((T,N)); tt_=np.arange(win)
    import pywt; f_=np.arange(1,26); Dw=np.zeros((T,N))
    for q0 in range(0,N,8):    # eight funds at a time to save memory
        J_=slice(q0,q0+8); W=sw(Zc[:,J_],win,axis=0).astype("float32"); X_=W-W[:,:,:1]-(W[:,:,-1:]-W[:,:,:1])*(tt_/(win-1)).astype("float32"); F=np.fft.rfft(X_*h,axis=2)[:,:,1:26].copy(); del X_; top=np.argsort(np.abs(F),2)[:,:,-3:]
        for k in range(3): i=top[:,:,k:k+1]; c=np.take_along_axis(F,i,2)[:,:,0]; w0=2*np.pi*f_[i[:,:,0]]/win; D[win-1:,J_]+=np.real(c*(np.exp(1j*w0*(win+4))-np.exp(1j*w0*(win-1))))
        co=pywt.wavedec(np.concatenate([W,W[:,:,::-1]],2),"db4",level=5,axis=2); co=[co[0]]+[np.zeros_like(c) for c in co[1:]]; sm=pywt.waverec(co,"db4",axis=2); Dw[win-1:,J_]=sm[:,:,win-12]-sm[:,:,win-32]; del W,F,co,sm
    add(b,"Fourier cycles",nz(D)); add(b,"Wavelet smoothing",nz(Dw))
    from scipy.signal import savgol_coeffs; add(b,"Savitzky-Golay slope",nz(filt(Zc,savgol_coeffs(61,3,deriv=1,pos=60,use='dot')[::-1]))); I=np.eye(200); d2=np.diff(I,2,axis=0); hp=np.linalg.inv(I+16000*d2.T@d2); add(b,"Hodrick-Prescott trend",nz(filt(Zc,(hp[-1]-hp[-2])[::-1])))
    lam=.02; r_=(4+lam-(8*lam+lam**2)**.5)/4; a_=1-r_**2; be=2*(2-a_)-4*(1-a_)**.5; lv=Zc[0].copy(); v_=np.zeros(N); K_=np.zeros((T,N))
    for t in range(1,T): p_=lv+v_; e=Zc[t]-p_; lv=p_+a_*e; v_=v_+be*e; K_[t]=v_
    add(b,"Kalman filter trend",nz(K_)); 
    a1=(1-np.sin(2*np.pi/20))/np.cos(2*np.pi/20); bp=np.zeros((T,N)); g_=.3; al=1/np.cos(2*np.pi*g_/20)-(1/np.cos(2*np.pi*g_/20)**2-1)**.5; bb=np.cos(2*np.pi/20)
    for t in range(2,T): bp[t]=.5*(1-al)*(Zc[t]-Zc[t-2])+bb*(1+al)*bp[t-1]-al*bp[t-2]
    add(b,"Band-pass cycle, 20 days",nz(bp-lag(bp,1)))
    def ssa(t,a):
        y=Zc[t-249:t+1,a]; o=np.zeros(len(a)); Lw=40
        for j in range(len(a)):
            q=y[:,j]-y[:,j].mean(); H_=sw(q,Lw).T; U,_,_=np.linalg.svd(H_@H_.T); U=U[:,:4]; pi=U[-1]; nu=(pi**2).sum(); R_=(U[:-1]@pi)/(1-nu); cur=list((U@(U.T@q[-Lw:]))[1:]); s0=cur[-1]
            for _ in range(5): cur.append(np.dot(R_,cur[-(Lw-1):]))
            o[j]=cur[-1]-s0
        return o
    add(b,"Singular spectrum forecast",nz(every(wk,ssa)))
    b="Probability"; add(b,"Hidden Markov model",nz(each(hmm,z,750))); add(b,"Bayesian change point",nz(each(bocpd,z))); add(b,"Markov chain, 3 days",nz(each(markov,z,3))); up_=ema(np.maximum(z0-.05,0),.03)-ema(np.maximum(-z0-.05,0),.03); C1=np.zeros((T,N)); gp=np.zeros(N); gn=np.zeros(N); st=np.zeros(N)
    for t in range(T): gp=np.maximum(0,gp+z0[t]-.1); gn=np.maximum(0,gn-z0[t]-.1); st=np.where(gp>8,1,np.where(gn>8,-1,st)); gp=np.where(gp>8,0,gp); gn=np.where(gn>8,0,gn); C1[t]=st
    add(b,"CUSUM alarm",C1); n_=np.cumsum(live,0); add(b,"Bayesian average (all history)",nz(np.cumsum(z0,0)/(n_+500)))
    dow=ix.dayofweek.values; nd=np.r_[dow[1:],0]; S=np.zeros((T,N)); 
    for d in range(5): c=pd.DataFrame(np.where((dow==d)[:,None],z0,np.nan)).rolling(750,min_periods=100).mean().values; S[nd==d]=c[nd==d]
    add(b,"Day-of-week averages",nz(S)); mo=ix.month.values; nm=np.r_[mo[1:],mo[-1]]; S=np.zeros((T,N)); mr=pd.DataFrame(z0).groupby([ix.year,ix.month]).mean()
    for t in range(750,T): y=ix.year[t]; k=[(yy,nm[t]) for yy in range(y-8,y) if (yy,nm[t]) in mr.index]; S[t]=mr.loc[k].mean().values if t==0 or nm[t]!=nm[t-1] or S[t-1].sum()==0 else S[t-1]
    add(b,"Same month in past years",cs(S))
    b="Linear algebra"; C_=lambda t,a,w=250:np.corrcoef(z0[t-w+1:t+1][:,a].T)
    def pcares(t,a): e,U=np.linalg.eigh(C_(t,a)); U=U[:,-5:]; q=z0[t-59:t+1][:,a]; rs_=q-q@U@U.T; c=np.cumsum(rs_,0); return -np.clip((c[-1]-c.mean(0))/c.std(0),-2,2)/2
    def pcamom(t,a): e,U=np.linalg.eigh(C_(t,a)); U=U[:,-5:]; f=(z0[t-119:t+1][:,a]@U); return U@np.clip(f.mean(0)/f.std(0)*11,-2,2)
    add(b,"PCA leftovers snap back",every(wk,pcares)); add(b,"PCA factor momentum",nz(every(wk,pcamom))); add(b,"Rank by past year",cs(rs(z,250)-rs(z,20))); add(b,"Rank by past week, reversed",cs(-rs(z,5)))
    mk=np.nanmean(z,1); mk0=np.nan_to_num(mk)[:,None]; bt=rm(z*mk0,250)/rm(mk0**2,250); add(b,"Low beta over high beta",cs(-bt)); add(b,"Low swing over high swing",cs(-vol))
    def var1(t,a): Y=z0[t-998:t+1][:,a]; X=z0[t-999:t][:,a]; B=np.linalg.solve(X.T@X+500*np.eye(len(a)),X.T@Y); return B
    def cached(fit,times):
        S=np.zeros((T,N)); 
        for i,t in enumerate(times):
            if t<1000: continue
            a=np.where(np.isfinite(x[t-999:t+1]).mean(0)>.95)[0]; B=fit(t,a); e=times[i+1] if i+1<len(times) else T; S[np.ix_(np.arange(t,e),a)]=z0[t:e][:,a]@B
        return S
    def rmt(t,a):
        X=z0[t-999:t][:,a]; Y=z0[t-998:t+1][:,a]; ex,Ux=np.linalg.eigh(X.T@X/1e3); Wx=Ux/np.sqrt(ex); ey,Uy=np.linalg.eigh(Y.T@Y/1e3); Wy=Uy/np.sqrt(ey); M=Wx.T@(X.T@Y/1e3)@Wy; U,s,V=np.linalg.svd(M); q=len(a)/1e3; edge=np.sqrt(4*q*(1-q)); s=np.where(s>edge,s,0); return Wx@(U*s)@V@np.linalg.inv(Wy)
    add(b,"Every market predicts every market",nz(cached(var1,reb))); add(b,"Random matrix cleaned version",nz(cached(rmt,reb)))
    def coint(times):
        S=np.zeros((T,N)); yr=[t for t in range(750,T) if t%250==0]
        for i,t in enumerate(yr):
            a=np.where(np.isfinite(x[t-500:t+1]).all(0))[0]; y=L[t-499:t+1][:,a]; o=[]
            for i1 in range(len(a)):
                for j1 in range(i1+1,len(a)):
                    p,q=y[:,i1],y[:,j1]; be_=np.cov(p,q)[0,1]/q.var(); e=p-be_*q; e=e-e.mean(); d=np.diff(e); l=e[:-1]; k=(l*d).sum()/(l*l).sum(); se=(d-k*l).std()/np.sqrt((l*l).sum()); o.append((k/se,a[i1],a[j1],be_))
            o.sort(); en=yr[i+1] if i+1<len(yr) else T
            for _,p,q,be_ in o[:20]: e=L[:,p]-be_*L[:,q]; u=e[t-499:t+1]; zt=np.clip((e[t:en]-u.mean())/u.std(),-2,2)/2; S[t:en,p]-=np.nan_to_num(zt)*.3; S[t:en,q]+=np.nan_to_num(zt)*.3*np.sign(be_)
        return S
    add(b,"Cointegrated pairs",np.clip(coint(None),-1,1))
    def levy(t,a): c=np.cumsum(z0[t-119:t+1][:,a],0); d=np.diff(c,axis=0); A=c[:-1].T@d; A=(A-A.T)/2/120; return (A.T@z0[t-4:t+1][:,a].sum(0))
    add(b,"Rough paths lead-lag",nz(every(wk,levy)))
    b="Chaos and information"; pe=each(permH,z); hd=each(higuchi,np.where(live,Zc,np.nan)); rk=lambda q:q-rm(q,500); add(b,"Low entropy, follow trend",nz(-rk(pe)*s20)); add(b,"Fractal dimension",nz((1.5-np.abs(hd))*s20)); add(b,"Nearest look-alike weeks",nz(each(knn,z))); add(b,"Compression predictor",nz(each(ctw,z)))
    def mi(t,a):
        X=np.sign(z0[t-999:t][:,a]); Y=np.sign(z0[t-998:t+1][:,a]); c=X.T@Y/999.; I=-np.log(1-np.clip(c**2,0,.99)); np.fill_diagonal(I,0); B=np.zeros_like(c); k=I.argmax(0); B[k,np.arange(len(a))]=c[k,np.arange(len(a))]; return B
    add(b,"Mutual information leader",nz(cached(mi,reb))); 
    qd=np.zeros((T,N)); tw=np.arange(250)-124.5; qv=tw**2-(tw**2).mean(); c=qv/(qv**2).sum(); add(b,"Bubble curvature, bet against",-nz(filt(Zc,c[::-1])))
    b="Risk physics"; risk=lambda s:np.repeat(np.where(np.nan_to_num(pd.Series(s).rolling(500,min_periods=250).rank(pct=True).values)>.8,0.,1.)[:,None],N,1); tb=np.zeros(T); ab=np.zeros(T)
    for t in range(500,T):
        if t%5==0:
            a=np.where(np.isfinite(x[t-250:t+1]).all(0))[0]; Cc=np.cov(z0[t-249:t+1][:,a].T)+.05*np.eye(len(a)); iC=np.linalg.inv(Cc); ev=np.linalg.eigvalsh(np.corrcoef(z0[t-59:t+1][:,a].T)); abv=ev[-max(1,len(a)//5):].sum()/ev.sum()
        q=z0[t][a]; tb[t]=q@iC@q/len(a); ab[t]=abv
    add(b,"Turbulence (Mahalanobis)",risk(pd.Series(tb).rolling(10).mean().values)); add(b,"Absorption ratio",risk(ab)); hk=each(hawkes,z); add(b,"Hawkes shock clusters",risk(np.nanmean(hk,1))); mkt=mk0[:,0]
    ab_=np.sort(np.abs(sw(np.minimum(mkt,0),250)),1)[:,::-1][:,:13]; hill=np.zeros(T); hill[249:]=np.log(ab_[:,:12]/ab_[:,12:13]).mean(1); add(b,"Extreme value tail index",risk(hill))
    from ripser import ripser as rip; cl=z0[:,[i for i in range(N)][:4]]; td=np.zeros(T)
    for t in range(500,T):
        td[t]=td[t-1] if t%5 else np.linalg.norm(np.diff(rip(cl[t-49:t+1],maxdim=1)["dgms"][1],axis=1))
    add(b,"Topology (persistent holes)",risk(td)); 
    add(b,"Swing targeting, market-wide",np.repeat(np.clip(.7*pd.Series(mkt).rolling(250,min_periods=100).std().values/pd.Series(mkt).rolling(20).std().values,.2,1)[:,None],N,1))
    try:
        v=pd.read_csv(f"{R}/data/VIX_1d.csv.gz",index_col=0); v.index=pd.to_datetime(v.index,utc=True).tz_localize(None).normalize(); vx=v[[c for c in v if c.lower().startswith("close")][0]].reindex(ix).ffill(limit=3).values/100; sp=pd.read_csv(f"{R}/wd/wide.csv.gz",index_col=0,parse_dates=True,usecols=[0,1]).iloc[:,0].reindex(ix).pct_change(); rv=(sp.rolling(20).std()*252**.5).values; add(b,"Volatility premium timing",np.repeat(np.clip((pd.Series(vx**2-rv**2).rolling(750,min_periods=250).rank(pct=True).values),0,1)[:,None],N,1))
    except Exception as e: print("VIX",e)
    b="Online learning"; g=np.nan_to_num(x); 
    def online(kind):
        W_=np.zeros((T,N)); a=live.any(0); w=np.ones(N)/N; pr=np.ones((T,N)); Pp=np.exp(np.nan_to_num(L))
        for t in range(260,T):
            on=live[t]&live[t-250]; 
            if not on.any(): continue
            w=np.where(on,w,0); w=w/w.sum() if w.sum()>0 else on/on.sum(); xt=1+g[t]
            if kind=="eg": w=w*np.exp(.05*xt/(w@xt))
            if kind=="pamr": e=w@xt; xb=xt-xt[on].mean(); l=max(0,e-.5); d=(xb[on]**2).sum(); w=simplex(np.where(on,w-min(l/max(d,1e-9),500)*xb,-9))
            if kind=="olmar": q=Pp[t-4:t+1].mean(0)/Pp[t]; xb=q-q[on].mean(); l=max(0,1.005-w@q); d=(xb[on]**2).sum(); w=simplex(np.where(on,w+min(l/max(d,1e-9),1e4)*xb,-9))
            if kind=="ftl": s=np.where(on,z0[max(0,t-1000):t+1].sum(0),-1e9); w=(s==s.max())*1.
            w=w/w.sum(); W_[t]=w
        return W_
    add(b,"Exponentiated gradient",online("eg"),"w"); add(b,"Passive-aggressive reversion",online("pamr"),"w"); add(b,"Moving-average reversion (OLMAR)",online("olmar"),"w"); add(b,"Follow the leader",online("ftl"),"w")
    G=np.zeros((T,N)); s=np.zeros((2,N))
    for t in range(T): s=s*.996+np.stack([z0[t],-z0[t]]); e=np.exp(np.clip(.05*s,-20,20)); G[t]=(e[0]-e[1])/e.sum(0)
    add(b,"Multiplicative weights",G); cn=np.ones(N); su=np.zeros(N); U_=np.zeros((T,N))
    for t in range(1,T): U_[t]=0; k=np.argsort(-(np.where(live[t],su/cn+np.sqrt(2*np.log(t+1)/cn),-9)))[:5]; U_[t,k]=1; cn=cn*.998+ (U_[t]>0); su=su*.998+z0[t]*(U_[t-1]>0)
    add(b,"Bandit (explore and exploit)",U_); st=((m(20)>0)*1+(m(60)>0)*2+(m(5)>0)*4+(vol>rm(vol,250))*8).astype(int); q=np.zeros((T,N))
    for j in range(N): y=np.zeros(T); qlearn(st[:,j],z0[:,j],y); q[:,j]=y
    add(b,"Q-learning",q)
    rng=np.random.default_rng(1); D_=rng.dirichlet(np.ones(N)*.5,300); lw=np.cumsum(np.log1p(g@D_.T),0); w=np.exp(lw-lw.max(1,keepdims=True)); add(b,"Universal portfolio (Cover)",(w@D_)/w.sum(1,keepdims=True),"w")
    b="Portfolio math"; rawx=np.nan_to_num(x)
    def port(kind):
        def f(t,a):
            y=rawx[t-249:t+1][:,a]; n=len(a); S=np.cov(y.T); sd=np.sqrt(np.diag(S)); c=S/np.outer(sd,sd)
            if kind=="ew": return np.ones(n)/n
            if kind=="ledoit": from sklearn.covariance import LedoitWolf; S=LedoitWolf().fit(y).covariance_
            if kind=="rmt": e,U=np.linalg.eigh(c); ed=(1+np.sqrt(n/250))**2; e=np.where(e<ed,e[e<ed].mean(),e); c2=(U*e)@U.T; q=np.sqrt(np.diag(c2)); S=c2/np.outer(q,q)*np.outer(sd,sd)
            if kind in("minvar","ledoit","rmt"):
                w=np.ones(n)/n; 
                for _ in range(300): w=w*np.sqrt(np.maximum((w@S@w)/np.maximum(S@w,1e-9),1e-3)); w/=w.sum()
                return w
            if kind=="erc":
                w=1/sd
                for _ in range(100): w=np.sqrt(w/np.maximum(S@w,1e-12)); w/=w.sum()
                return w
            if kind=="hrp":
                from scipy.cluster.hierarchy import linkage,leaves_list; from scipy.spatial.distance import squareform
                o=leaves_list(linkage(squareform(np.sqrt(np.clip((1-c)/2,0,1)),checks=False),"single")); w=np.ones(n); st=[list(o)]
                while st:
                    k=st.pop(); 
                    if len(k)<2: continue
                    A_,B_=k[:len(k)//2],k[len(k)//2:]; cv=lambda i:(lambda iv:iv@S[np.ix_(i,i)]@iv)((1/np.diag(S)[i])/(1/np.diag(S)[i]).sum()); va,vb=cv(A_),cv(B_); w[A_]*=vb/(va+vb); w[B_]*=va/(va+vb); st+=[A_,B_]
                return w
            mu=y.mean(0); 
            if kind=="bl": mu=.1*mu+.9*(S@(np.ones(n)/n))*3
            w=np.linalg.solve(S+1e-3*np.trace(S)/n*np.eye(n),mu); return w/np.abs(w).sum()
        return every(reb,f)
    for k,n_ in (("ew","Equal weight"),("erc","Risk parity"),("minvar","Minimum variance"),("ledoit","Minimum variance, shrunk"),("rmt","Minimum variance, random matrix"),("hrp","Hierarchical risk parity"),("mv","Markowitz best mix"),("bl","Black-Litterman style")): add(b,n_,port(k),"w")
    b="Folk math"; hi,lo=pd.DataFrame(Zc).rolling(120).max().values,pd.DataFrame(Zc).rolling(120).min().values; f=(hi-Zc)/(hi-lo); near=lambda q:np.abs(f-q)<.03; add(b,"Fibonacci levels",np.where(near(.382)|near(.5)|near(.618),np.sign(ema(z,1/60.)),0)); add(b,"Fibonacci averages 21/55",np.sign(ema(z,2/22.)-ema(z,2/56.)))
    ph=((ix-pd.Timestamp("2000-01-06 18:14")).total_seconds().values/86400%29.530588)/29.530588; add(b,"Moon phase",np.repeat(np.cos(2*np.pi*ph)[:,None],N,1)); add(b,"Gann 144-day square",np.sign(np.nan_to_num(rs(z,5)-rs(lag(z,144),5)))*.5)
    from mpmath import mp; mp.dps=T+50; pi=np.array([int(c) for c in str(mp.pi)[2:T+2]]); add("Fake","Digits of pi",np.stack([np.where(np.roll(pi,j*7)>=5,1.,-1.) for j in range(N)],1))
    b="Machine learning"; ft=[m(1),m(5),m(20),m(60),m(120),m(250),zz,np.log(vol/rsd(x,250)),sk,up*10,bt,H,cs(m(5)),cs(m(60)),cs(m(250)),np.repeat(rm(mk0,20)*4,N,1),np.repeat(rm(mk0,120)*10,N,1),kap*10]; X=np.clip(np.nan_to_num(np.stack(ft,2)),-5,5).astype("float32"); y5=lag(rs(z,5),0); Y=np.full((T,N),np.nan); Y[:-6]=(rs(z,5)/5**.5)[6:]
    from sklearn.linear_model import Ridge,LassoCV,LogisticRegression; from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor; from sklearn.neural_network import MLPRegressor; from sklearn.neighbors import KNeighborsRegressor; from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis; from sklearn.cross_decomposition import PLSRegression; from sklearn.kernel_approximation import Nystroem; from sklearn.pipeline import make_pipeline; from sklearn.svm import LinearSVC; from sklearn.gaussian_process import GaussianProcessRegressor; from sklearn.gaussian_process.kernels import RBF,WhiteKernel; from sklearn.naive_bayes import GaussianNB
    class Search:   # genetic-style brute force: best of 3000 random formulas on the training years
        def fit(s,A,y): g=np.random.default_rng(3); B=g.standard_normal((A.shape[1],3000))*(g.random((A.shape[1],3000))<.2); yy=y-y.mean(); C=np.cov(A.T); c=((A-A.mean(0)).T@yy/len(y))@B/np.sqrt(np.einsum('ij,ij->j',B,C@B)); k=np.nanargmax(np.abs(c)); s.b=B[:,k]*np.sign(c[k]); return s
        def predict(s,A): return A@s.b
    M={"Ridge regression":(lambda:Ridge(1000),0,1),"Lasso":(lambda:LassoCV(cv=4,alphas=20),0,1),"Logistic regression":(lambda:LogisticRegression(C=.01),1,1),"Naive Bayes":(lambda:GaussianNB(),1,1),"Quadratic discriminant":(lambda:QuadraticDiscriminantAnalysis(reg_param=.1),1,1),"Partial least squares":(lambda:PLSRegression(2),0,1),"Random forest":(lambda:RandomForestRegressor(150,max_depth=6,min_samples_leaf=200,max_features=.4,n_jobs=2,random_state=0),0,2),"Gradient boosting":(lambda:HistGradientBoostingRegressor(max_depth=4,learning_rate=.03,max_iter=150,min_samples_leaf=300,l2_regularization=10),0,1),"Neural network":(lambda:MLPRegressor(hidden_layer_sizes=(32,16),alpha=1,learning_rate_init=1e-3,max_iter=15,early_stopping=True,random_state=0),0,1),"Support vector machine":(lambda:make_pipeline(Nystroem(gamma=.03,n_components=150,random_state=0),LinearSVC(C=.001)),1,2),"K nearest neighbours":(lambda:KNeighborsRegressor(300),0,4),"Gaussian process":(lambda:GaussianProcessRegressor(RBF(8.)+WhiteKernel(20.),optimizer=None),0,30),"Best of 3,000 random formulas":(lambda:Search(),0,1)}
    yrs=range(2008,ix[-1].year+1); p_={k:np.zeros((T,N)) for k in M}; yr=ix.year.values
    import gc,resource; gc.collect(); print('before learning, GB now',round(int(open('/proc/self/statm').read().split()[1])*4096/1e9,1),'peak',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,1),flush=True)
    for y in yrs:
        te=np.where(yr==y)[0]; hi_=te[0]-7; tr=np.arange(max(260,hi_-1500),hi_); ok=np.isfinite(Y[tr])&live[tr]; A=X[tr][ok]; b_=np.clip(Y[tr][ok],-4,4); Q=X[te].reshape(-1,X.shape[2])
        for k,(mk_,cls,th) in M.items():
            A1,b1=A[::th],b_[::th]; mo_=mk_().fit(A1,(b1>0).astype(int) if cls else b1); q=(mo_.predict_proba(Q)[:,1]-.5 if hasattr(mo_,"predict_proba") else mo_.decision_function(Q)) if cls else np.concatenate([np.ravel(mo_.predict(Q[i:i+1500])) for i in range(0,len(Q),1500)]); p_[k][te]=q.reshape(len(te),N); del mo_
        print(y,round(int(open('/proc/self/statm').read().split()[1])*4096/1e9,1),end=' ',flush=True)
    for k in M: add(b,k,nz(p_[k]))
    al=[v[1] for v in O.values() if v[0]!="Fake"]; add("Baseline","Hold everything",np.ones((T,N))); import resource; print("peak GB",round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,1)); print("built",len(O),"in",round(time.time()-t0),"s"); return O,x,vol
def score(O,x,vol,ix,cost=3e-4):
    T,N=x.shape; g=np.nan_to_num(x); out={}; WW={}
    for n,(b,S,k) in O.items():
        w=S*(.10/252**.5/np.maximum(vol,1e-3))/np.maximum((np.abs(np.where(np.isfinite(vol),1,0))).sum(1,keepdims=True),1) if k=="s" else S.astype(float); w=np.nan_to_num(w); wl=np.zeros_like(w); wl[2:]=w[1:-1]    # decided t, traded close t+1, earns from t+2
        raw=(wl*g).sum(1); sd=pd.Series(raw).rolling(250,min_periods=120).std().shift(2).values*252**.5; sc=np.nan_to_num(np.where(sd>1e-5,.10/sd,0)); sc=pd.Series(sc).ewm(span=20).mean().values; gr=np.abs(wl).sum(1); sc=np.minimum(sc,np.where(gr>1e-9,2/np.maximum(gr,1e-9),0)); W=wl*sc[:,None]; out[n]=(W*g).sum(1)-np.abs(np.diff(W,axis=0,prepend=0)).sum(1)*cost; WW[n]=W.astype("float32")
    return pd.DataFrame(out,index=ix),WW
if __name__=="__main__":
    for u in sys.argv[1:]:
        P,r,ff=data(u); O,x,vol=build(P,r,ff); D,W=score(O,x,vol,P.index); pickle.dump(dict(D=D,W=W,b={k:v[0] for k,v in O.items()},x=x,cols=list(P)),open(f"/tmp/exam{u}.pkl","wb")); s=D["2017":]; print(u,P.shape,"judge per-risk top",(s.mean()/s.std()*252**.5).sort_values(ascending=False).round(2).head(8).to_dict())
