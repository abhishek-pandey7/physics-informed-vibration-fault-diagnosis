"""Seed-0 search over lgb7 / ExtraTrees settings, scored in the 02 blend (the other model kept at its 02 setting)."""
import os, sys, time, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from blend import *; from sklearn.ensemble import ExtraTreesClassifier
df,y=load_y(); Z=base('train'); L0=np.load('cache/scr_lgb7.npy'); E0=np.load('cache/scr_et.npy'); ref=(L0+E0)/2
X=[pd.concat([Z,pd.read_parquet(f'cache/gen_0_{f}.parquet')],axis=1) for f in range(5)]; FD=folds(y,0)
def oof(fit):
    P=np.zeros((len(y),5))
    for f,(a,b) in enumerate(FD): P[b]=fit(X[f].iloc[a],y[a]).predict_proba(X[f].iloc[b])
    return P
LG=[dict(num_leaves=7,min_child_samples=100,n_estimators=450,colsample_bytree=.2,learning_rate=.04),           # 02 setting (reference)
    dict(num_leaves=4,min_child_samples=100,n_estimators=900,colsample_bytree=.2,learning_rate=.04),
    dict(num_leaves=7,min_child_samples=50,n_estimators=450,colsample_bytree=.35,learning_rate=.04),
    dict(num_leaves=7,min_child_samples=100,n_estimators=900,colsample_bytree=.2,learning_rate=.02,reg_lambda=1),
    dict(num_leaves=11,min_child_samples=200,n_estimators=500,colsample_bytree=.15,learning_rate=.03,reg_alpha=1),
    dict(num_leaves=7,min_child_samples=100,n_estimators=450,colsample_bytree=.2,learning_rate=.04,extra_trees=True)]
ET=[dict(min_samples_leaf=1,max_features=.3),dict(min_samples_leaf=5,max_features=.3),dict(min_samples_leaf=3,max_features=.5),dict(min_samples_leaf=3,max_features=.15),dict(min_samples_leaf=3,max_features=.3,criterion='entropy')]
for i,kw in enumerate(LG[1:]):
    T=time.time(); P=oof(lambda a,b:lgb.LGBMClassifier(**{**PARAMS,**kw},random_state=0).fit(a,b)); B=(P+E0)/2; np.save(f'cache/tune_lgb{i+1}.npy',P)
    report(y,B,f'lgb {kw} in blend ({time.time()-T:.0f}s)'); paired(y,ref,B,'vs 02 seed-0')
for i,kw in enumerate(ET):
    T=time.time(); P=oof(lambda a,b:ExtraTreesClassifier(500,n_jobs=6,random_state=0,**kw).fit(a,b)); B=(L0+P)/2; np.save(f'cache/tune_et{i}.npy',P)
    report(y,B,f'ET {kw} in blend ({time.time()-T:.0f}s)'); paired(y,ref,B,'vs 02 seed-0')
