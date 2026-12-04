import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.argv=[sys.argv[0]]+sys.argv[1:]
src=open(sys.argv[2]+'/15_llr.py').read().split("llr=np.zeros(len(y)); sk=")[0]; exec(src)
import lightgbm as lgb
from sklearn.model_selection import cross_val_predict
P=np.load(f'{OUT}/P4.npy')
# posterior mean of log G from NON-1X components, for confident-healthy rows
H=(y==1)&(P[:,1]>.5); rng=np.random.default_rng(0); half=rng.random(len(y))<.5
post=np.zeros(len(y)); sdv=np.zeros(len(y)); gg=np.arange(-6.5,.5,.02)
for T in np.unique(ty):
    for A_,B_ in [(half,~half),(~half,half)]:
        g=H&A_&(ty==T); mu=np.median((l1-load)[g]); sd=(l1-load)[g].std(); fv={k:kde((V[k]-l1)[g]) for k in V}
        r=np.where(H&B_&(ty==T))[0]; LLg=np.stack([-.5*((x-load[r]-mu)/sd)**2+sum(lk(fv[k],V[k][r]-x) for k in V) for x in gg],1)
        W=np.exp(LLg-LLg.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); m=(W*gg).sum(1); post[r]=m; sdv[r]=np.sqrt((W*gg**2).sum(1)-m**2)
e=(l1-post)[H]; print('healthy log1X: explicit-model residual std %.4f  model-claimed posterior std %.4f'%(e.std(),np.sqrt((sdv[H]**2).mean())),' z-kurt %.2f'%(((e/sdv[H])**4).mean()))
# anything left that predicts the residual?
F=pd.read_pickle(f'{OUT}/F.pkl'); X=np.load(f'{D}/train_vibration.npy').astype(np.float32)
drop=[c for c in F if c in('la1','rat12','rat13','la2','la3') ]
Q=F.drop(columns=drop+[c for c in F if c.startswith('rat')]).copy(); Q['mean']=X.mean(1); Q['pw']=df.power_kw
sp=np.abs(np.fft.rfft(X*np.hanning(2048),axis=1)); Q['lf']=np.log(sp[:,2:7].mean(1)); Q['hf']=np.log(sp[:,1005:1024].mean(1)); Q['post']=post
Q=Q[H]; pr=cross_val_predict(lgb.LGBMRegressor(n_estimators=300,learning_rate=.03,num_leaves=8,min_child_samples=40,verbose=-1,n_jobs=8),Q,e,cv=5)
print('leftover R2 from all other features: %.4f'%(1-((e-pr)**2).mean()/e.var()))
m=lgb.LGBMRegressor(n_estimators=300,learning_rate=.03,num_leaves=8,min_child_samples=40,verbose=-1,n_jobs=8,importance_type='gain').fit(Q,e); print(pd.Series(m.feature_importances_,Q.columns).sort_values(ascending=False).head(12).round(1).to_dict())
# simulated Bayes ceiling for healthy vs imbalance under the fitted model (no label noise)
o,p,d=fit_llr(np.ones(len(y),bool),None); pri=np.log(.197/.291)
n=200000; f={}; err=0;tot=0; ehi=eih=0
for T,wt in zip(*np.unique(ty,return_counts=True)):
    g=H&(ty==T); mu=np.median((l1-load)[g]); sd=(l1-load)[g].std(); R_={k:(V[k]-l1)[g] for k in V}; fv={k:kde(R_[k]) for k in V}; nn=int(n*wt/len(y))
    im=rng.random(nn)<.197/(.197+.291); G0=rng.normal(mu,sd,nn); sv=np.where(im,rng.choice(d,nn,p=p),0); x1=G0+sv
    idx=rng.integers(0,g.sum(),nn); vv={k:G0+R_[k][idx] for k in V}
    LLd=np.stack([-.5*((x1-dd-mu)/sd)**2+sum(lk(fv[k],vv[k]-x1+dd) for k in V) for dd in d],1); mx=LLd.max(1,keepdims=True)
    li=np.log((np.exp(LLd-mx)*p).sum(1)+1e-300)+mx[:,0]; l=li-LLd[:,np.argmin(abs(d))]+pri; c=(l>0); ehi+=(c&~im).sum(); eih+=(~c&im).sum(); tot+=nn
k=(.197+.291)*20000/tot; print('SIMULATED Bayes-optimal errors per 20k rows: healthy->imb %.0f, imb->healthy %.0f'%(ehi*k,eih*k)); 
q=P.argmax(1); print('observed OOF: healthy->imb',((y==1)&(q==2)).sum(),' imb->healthy',((y==2)&(q==1)).sum(),'(includes ~50 label-noise rows total)')
