import sys; sys.path.insert(0,'src')
from exact import *
_,y=load_y(); P=np.load('cache/oof_final.npy'); df,V=components('train'); V['nm']='train'; V=prep(V,df)
rows=np.arange(len(y)); H=np.where(y==1)[0]; I=np.where(y==2)[0]
# 1) real data, out-of-fold
llr=np.zeros(len(y)); pr=np.log(len(I)/len(H))
for a,b in StratifiedKFold(5,shuffle=True,random_state=0).split(rows,y):
    m=Exact(V).fit(np.intersect1d(a,H),np.intersect1d(a,I)); llr[b]=m.llr(b)
print('edges',{k:np.round(v,4) for k,v in m.E.items()}); print('severity quantiles',[round(float(np.exp(DG[np.searchsorted(np.cumsum(m.p),q)])),2) for q in (.01,.05,.25,.5,.75,.95)])
pair=(y==1)|(y==2); yy=y[pair]==2; e=((llr[pair]+pr>0)!=yy).sum(); print('REAL: exact-likelihood alone, pair errors',e,'(old likelihood alone 278, final model 241; all incl. ~50 label-noise rows)',flush=True)
np.save('cache/exact_llr_oof0.npy',llr)
# 2) simulate from the same fitted model -> best possible error count
rng=np.random.default_rng(0); n=60000; src=rng.choice(H,n); Vs={k:(np.asarray(v)[src] if np.ndim(v)==1 and len(v)==len(y) else v) for k,v in V.items()}
mu=m.mu[Vs['ty']].values+Vs['base']; g=mu+m.sd[Vs['ty']].values*rng.standard_normal(n)
imb=rng.random(n)<len(I)/(len(I)+len(H)); s=np.where(imb,DG[rng.choice(len(DG),n,p=m.p)],0.)
mnt=np.where(df.sensor_mount.values[src]=='motor_base',1.5,1.)
un=rng.uniform(*m.E['n'],n); Vs['n']=g+np.log(un)+.025*rng.standard_normal(n); sig=np.exp(g)*un*mnt; Vs['sc']=sig*np.sqrt(2/N)
for k in CMP:
    A=np.exp(g)*rng.uniform(*m.E[k],n); Vs[k]=np.log(np.abs(A+Vs['sc']*(rng.standard_normal(n)+1j*rng.standard_normal(n)))+1e-9)
Vs['l1']=g+s; ms=Exact(Vs); ms.mu,ms.sd,ms.E,ms.p=m.mu,m.sd,m.E,m.p
ls=ms.llr(np.arange(n)); err=((ls+pr>0)!=imb).sum()*pair.sum()/n
print(f'SIMULATED best possible pair errors per {pair.sum()} rows: {err:.0f}   (our final model: ~184 real errors)')
