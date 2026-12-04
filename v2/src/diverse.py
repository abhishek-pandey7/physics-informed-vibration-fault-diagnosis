import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *; from gencache import folds; import time
from sklearn.ensemble import ExtraTreesClassifier
df,y=load_y()
for k in ('baseline','gen','gk'):
    q=np.load(f'cache/oof_{k}.npy').argmax(1); f,e,n=clean_f1(y,q); print(f'{k}: noisy F1 {f1_score(y,q,average="macro"):.5f}  predicted CLEAN F1 {f:.4f}  (noise rate {e:.4f}, real errors {n:.0f})',flush=True)
Z=pd.concat([pd.read_parquet('cache/feat_train.parquet'),pd.read_parquet('cache/knock_train.parquet')],axis=1); G=np.load('cache/oof_gk.npy')
def mk(**kw): return lambda Z,y,s: lgb.LGBMClassifier(**{**PARAMS,**kw},random_state=s).fit(Z,y)
models={'ET leaf3':lambda Z,y,s:ExtraTreesClassifier(500,min_samples_leaf=3,max_features=.3,n_jobs=12,random_state=s).fit(Z,y),
 'lgb leaves7 mc100':mk(num_leaves=7,min_child_samples=100,n_estimators=450,colsample_bytree=.2),
 'lgb strongly regularised':mk(num_leaves=7,min_child_samples=200,n_estimators=300,colsample_bytree=.15,reg_lambda=30,subsample=.6)}
for tag,fit in models.items():
    T=time.time(); p=np.zeros((len(y),5))
    for f,(a,b) in enumerate(folds(y,0)):
        X=pd.concat([Z,pd.read_parquet(f'cache/gen_0_{f}.parquet')],axis=1); p[b]=fit(X.iloc[a],y[a],0).predict_proba(X.iloc[b])
    q=p.argmax(1); bl=(.5*G+.5*p).argmax(1); np.save('cache/div_'+tag.replace(' ','_')+'.npy',p); print(tag,'1-seed F1 %.5f'%f1_score(y,q,average='macro'),'errors',(q!=y).sum(),'clean %.4f'%clean_f1(y,q)[0],'| 50/50 blend errors',(bl!=y).sum(),'sec',round(time.time()-T),flush=True)
