import os,sys; sys.path.insert(0,'src')
from genmodel import *; from sklearn.model_selection import cross_val_predict
df,V=components('train'); _,y=load_y(); P=np.load('cache/oof_blend.npy'); Z=pd.concat([pd.read_parquet('cache/feat_train.parquet'),pd.read_parquet('cache/knock_train.parquet')],axis=1)
rng=np.random.default_rng(0); half=rng.random(len(y))<.5; H=(y==1)&(P[:,1]>.5); post=np.zeros(len(y)); sd=np.zeros(len(y))
# posterior of log G from everything except 1X
for tr,te in [(half,~half),(~half,half)]:
    M=fit(V,y,tr); L=np.zeros((len(y),len(GG)))
    for j,g in enumerate(GG):
        x=look(M['n'],V['n']-g)
        for k in ('h50','h100','t'): x=x+np.where(V[k+'_ok'],look(M[k],V[k]-g),0)
        for T in TONE:
            r=V['ty']==T; mu,s=M[T]; x[r]+=-.5*((g-V['base'][r]-mu)/s)**2+look(M[T,'a2'],V['a2'][r]-g)+look(M[T,'a3'],V['a3'][r]-g)
        L[:,j]=x
    W=np.exp(L-L.max(1,keepdims=True)); W/=W.sum(1,keepdims=True); m=(W*GG).sum(1); post[te]=m[te]; sd[te]=np.sqrt(np.maximum((W*GG**2).sum(1)-m**2,0))[te]
e=(V['l1']-post)[H]; print('healthy 1X prediction: residual sd %.4f  claimed %.4f'%(e.std(),np.sqrt((sd[H]**2).mean())))
X=np.load('data/train_vibration.npy').astype(np.float32)
# exclude anything that contains 1X (directly, via ratios, or total energy); keep independent measurements
keep=[c for c in Z if not (c in('la1','rat12','rat13','lev1','n_1','nall_1','s_hi','s_lo','hi_wo_top_1','half_1','h100_1','h50_1') or c.endswith('_1') or c in('e1_1x','e2_1x'))]
Q=Z[keep].copy(); Q['post']=post; Q['mean']=X.mean(1); Q['dens_n']=V['n']
pr=cross_val_predict(lgb.LGBMRegressor(n_estimators=250,learning_rate=.03,num_leaves=7,min_child_samples=60,colsample_bytree=.3,verbose=-1,n_jobs=8),Q[H],e,cv=5); print('leftover R2 %.4f -> residual sd %.4f'%(1-((e-pr)**2).mean()/e.var(),(e-pr).std()))
m=lgb.LGBMRegressor(n_estimators=250,learning_rate=.03,num_leaves=7,min_child_samples=60,colsample_bytree=.3,verbose=-1,n_jobs=8,importance_type='gain').fit(Q[H],e); print(pd.Series(m.feature_importances_,Q.columns).sort_values(ascending=False).head(12).round(1).to_dict())
for k in ('mean',): print('corr of e with |mean|/G',np.corrcoef(e,(np.abs(X.mean(1))/np.exp(post))[H])[0,1].round(3))
# what do the missed imbalance rows look like
q=P.argmax(1); mi=(y==2)&(q==1); fa=(y==1)&(q==2); ok=(y==2)&(q==2)
d=V['l1']-post; print('1X/G estimate median: missed imbalance %.2f, healthy->imb %.2f, healthy %.2f, caught imbalance %.2f'%tuple(np.exp(np.median(d[m_])) for m_ in (mi,fa,H,ok)))
